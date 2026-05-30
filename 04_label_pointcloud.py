from pathlib import Path
from collections import Counter, defaultdict
import json

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

from colmap_io import (
    camera_params_to_pinhole,
    qvec2rotmat,
    read_cameras_binary,
    read_images_binary,
    read_points3d_binary,
)
from common import class_maps, load_config, outputs_dir, scene_dir


def latest_3dgs_ply():
    pc_root = outputs_dir() / "3dgs_model" / "point_cloud"
    plys = sorted(pc_root.glob("iteration_*/point_cloud.ply"))
    if not plys:
        raise RuntimeError("No 3DGS point_cloud.ply found. Run 02_train_3dgs.py first.")
    return plys[-1]


def read_xyz_rgb_from_ply(path):
    ply = PlyData.read(str(path))
    vertex = ply["vertex"].data
    xyz = np.column_stack([vertex["x"], vertex["y"], vertex["z"]]).astype(np.float64)
    if all(name in vertex.dtype.names for name in ["red", "green", "blue"]):
        rgb = np.column_stack([vertex["red"], vertex["green"], vertex["blue"]]).astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 180, dtype=np.uint8)
    return xyz, rgb


def load_colmap_scene():
    sparse = scene_dir() / "sparse" / "0"
    cameras = read_cameras_binary(sparse / "cameras.bin")
    images = read_images_binary(sparse / "images.bin")
    points = read_points3d_binary(sparse / "points3D.bin")
    return cameras, images, points


def load_masks():
    mask_dir = outputs_dir() / "masks"
    masks = {}
    for path in mask_dir.glob("*_mask.png"):
        # Image names come from stems; DJI_0001.JPG -> mask DJI_0001_mask.png.
        name_stem = path.name[:-len("_mask.png")]
        mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if mask is not None:
            if mask.ndim == 3:
                mask = mask[:, :, 0]
            masks[name_stem] = mask
    if not masks:
        raise RuntimeError("No masks found. Run 03_yoloe_segment.py first.")
    return masks


def project_points(xyz, image, camera):
    fx, fy, cx, cy = camera_params_to_pinhole(camera)
    r = qvec2rotmat(image.qvec)
    xyz_cam = xyz @ r.T + image.tvec.reshape(1, 3)
    z = xyz_cam[:, 2]
    valid = z > 1e-6
    u = fx * xyz_cam[:, 0] / z + cx
    v = fy * xyz_cam[:, 1] / z + cy
    valid &= (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
    return u, v, valid


def vote_labels(xyz, cameras, images, masks, min_votes):
    votes = [Counter() for _ in range(len(xyz))]
    for image in images.values():
        stem = Path(image.name).stem
        mask = masks.get(stem)
        if mask is None:
            continue
        camera = cameras[image.camera_id]
        u, v, valid = project_points(xyz, image, camera)
        idxs = np.flatnonzero(valid)
        if len(idxs) == 0:
            continue
        uu = np.rint(u[idxs]).astype(np.int32)
        vv = np.rint(v[idxs]).astype(np.int32)
        uu = np.clip(uu, 0, mask.shape[1] - 1)
        vv = np.clip(vv, 0, mask.shape[0] - 1)
        labels = mask[vv, uu]
        for point_idx, label in zip(idxs, labels):
            label = int(label)
            if label > 0:
                votes[point_idx][label] += 1

    final = np.zeros(len(xyz), dtype=np.uint8)
    support = np.zeros(len(xyz), dtype=np.uint16)
    for i, counter in enumerate(votes):
        if not counter:
            continue
        label, count = counter.most_common(1)[0]
        if count >= min_votes:
            final[i] = label
            support[i] = count
    return final, support


def write_labeled_ply(path, xyz, rgb, labels, supports, colors=None):
    out_rgb = rgb.copy()
    if colors is not None:
        for label, color in colors.items():
            out_rgb[labels == label] = color

    vertices = np.empty(
        len(xyz),
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("label", "u1"),
            ("votes", "u2"),
        ],
    )
    vertices["x"] = xyz[:, 0]
    vertices["y"] = xyz[:, 1]
    vertices["z"] = xyz[:, 2]
    vertices["red"] = out_rgb[:, 0]
    vertices["green"] = out_rgb[:, 1]
    vertices["blue"] = out_rgb[:, 2]
    vertices["label"] = labels
    vertices["votes"] = supports
    PlyData([PlyElement.describe(vertices, "vertex")], text=False).write(str(path))


def sparse_xyz_rgb(points):
    ids = sorted(points)
    xyz = np.array([points[i].xyz for i in ids], dtype=np.float64)
    rgb = np.array([points[i].rgb for i in ids], dtype=np.uint8)
    return xyz, rgb


def label_and_write(tag, xyz, rgb, cameras, images, masks, colors, min_votes):
    labels, supports = vote_labels(xyz, cameras, images, masks, min_votes)
    raw_path = outputs_dir() / f"labeled_{tag}_points.ply"
    color_path = outputs_dir() / f"labeled_{tag}_points_colorized.ply"
    write_labeled_ply(raw_path, xyz, rgb, labels, supports)
    write_labeled_ply(color_path, xyz, rgb, labels, supports, colors)
    counts = defaultdict(int)
    for label in labels:
        counts[int(label)] += 1
    return raw_path, color_path, dict(counts)


def main():
    config = load_config()
    names, cn_names, colors, _ = class_maps(config)
    cameras, images, points = load_colmap_scene()
    masks = load_masks()
    min_votes = int(config.get("min_votes", 1))

    sparse_xyz, sparse_rgb = sparse_xyz_rgb(points)
    sparse_raw, sparse_color, sparse_counts = label_and_write(
        "sparse", sparse_xyz, sparse_rgb, cameras, images, masks, colors, min_votes
    )

    dense_ply = latest_3dgs_ply()
    dense_xyz, dense_rgb = read_xyz_rgb_from_ply(dense_ply)
    dense_raw, dense_color, dense_counts = label_and_write(
        "3dgs", dense_xyz, dense_rgb, cameras, images, masks, colors, min_votes
    )

    def convert_counts(counts):
        return {
            cn_names.get(label, str(label)): int(counts.get(label, 0))
            for label in names
        }

    summary = {
        "labels": {str(i): {"name": names[i], "cn": cn_names[i]} for i in names},
        "sparse": {
            "num_points": int(len(sparse_xyz)),
            "counts": convert_counts(sparse_counts),
            "ply": str(sparse_raw),
            "colorized_ply": str(sparse_color),
        },
        "3dgs": {
            "source_ply": str(dense_ply),
            "num_points": int(len(dense_xyz)),
            "counts": convert_counts(dense_counts),
            "ply": str(dense_raw),
            "colorized_ply": str(dense_color),
        },
    }
    (outputs_dir() / "label_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
