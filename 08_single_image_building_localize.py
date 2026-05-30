from pathlib import Path
import json

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

from colmap_io import camera_params_to_pinhole, qvec2rotmat, read_cameras_binary, read_images_binary
from common import ROOT, load_config, outputs_dir, scene_dir


SH_C0 = 0.28209479177387814
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
TARGET_LABEL_ID = 2
TARGET_NAME = "tree"
TARGET_RGB = np.array([35, 200, 80], dtype=np.uint8)
BACKGROUND_TINT = np.array([150, 150, 150], dtype=np.uint8)


def latest_3dgs_ply():
    point_root = outputs_dir() / "3dgs_model" / "point_cloud"
    plys = sorted(point_root.glob("iteration_*/point_cloud.ply"))
    if not plys:
        raise RuntimeError("No 3DGS point_cloud.ply found under outputs/3dgs_model/point_cloud.")
    return plys[-1]


def load_colmap_model():
    sparse = scene_dir() / "sparse" / "0"
    cameras = read_cameras_binary(sparse / "cameras.bin")
    images = read_images_binary(sparse / "images.bin")
    return cameras, images


def choose_test_image(images):
    mask_dir = outputs_dir() / "masks"
    for image in sorted(images.values(), key=lambda item: item.name):
        mask_path = mask_dir / f"{Path(image.name).stem}_mask.png"
        if not mask_path.exists():
            continue
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is not None and np.any(mask == TARGET_LABEL_ID):
            return image
    for image in sorted(images.values(), key=lambda item: item.name):
        return image
    raise RuntimeError("No registered COLMAP images found.")


def find_image_file(image_name):
    candidates = [
        scene_dir() / "images" / image_name,
        scene_dir() / "input" / image_name,
        Path(load_config()["source_images"]) / image_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    stem = Path(image_name).stem
    for root in [scene_dir() / "images", scene_dir() / "input", Path(load_config()["source_images"])]:
        if not root.exists():
            continue
        matches = [p for p in root.iterdir() if p.is_file() and p.stem == stem and p.suffix.lower() in IMAGE_SUFFIXES]
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Cannot find image file for registered image {image_name}")


def ensure_target_mask(image_path, image_name, config):
    mask_dir = outputs_dir() / "single_building_localization"
    mask_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(image_name).stem
    existing = outputs_dir() / "masks" / f"{stem}_mask.png"
    if existing.exists():
        mask = cv2.imread(str(existing), cv2.IMREAD_UNCHANGED)
        if mask is not None:
            return (mask[:, :, 0] if mask.ndim == 3 else mask), existing

    from ultralytics import YOLOE

    model_path = ROOT / config["yolo_model"]
    model = YOLOE(str(model_path))
    model.set_classes([TARGET_NAME], model.get_text_pe([TARGET_NAME]))
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    result = model.predict(
        source=str(image_path),
        imgsz=int(config.get("yolo_imgsz", 960)),
        conf=float(config.get("yolo_conf", 0.05)),
        iou=0.45,
        verbose=False,
    )[0]
    if result.masks is not None and result.boxes is not None and len(result.boxes) > 0:
        confidences = result.boxes.conf.cpu().numpy()
        masks = result.masks.data.cpu().numpy()
        for index in np.argsort(confidences):
            resized = cv2.resize(masks[index], (width, height), interpolation=cv2.INTER_NEAREST)
            mask[resized > 0.5] = TARGET_LABEL_ID
    out = mask_dir / f"{stem}_{TARGET_NAME}_mask.png"
    cv2.imwrite(str(out), mask)
    return mask, out


def read_gaussian_vertices(path):
    ply = PlyData.read(str(path))
    vertex = ply["vertex"].data
    xyz = np.column_stack([vertex["x"], vertex["y"], vertex["z"]]).astype(np.float64)
    return ply, vertex.copy(), xyz


def project_points(xyz, image, camera):
    fx, fy, cx, cy = camera_params_to_pinhole(camera)
    rotation = qvec2rotmat(image.qvec)
    xyz_camera = xyz @ rotation.T + image.tvec.reshape(1, 3)
    depth = xyz_camera[:, 2]
    valid = depth > 1e-6
    u = fx * xyz_camera[:, 0] / depth + cx
    v = fy * xyz_camera[:, 1] / depth + cy
    valid &= (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
    return u, v, depth, valid


def visible_points_by_depth(u, v, depth, valid, width, height, tolerance=0.03):
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        return indices
    uu = np.rint(u[indices]).astype(np.int32)
    vv = np.rint(v[indices]).astype(np.int32)
    uu = np.clip(uu, 0, int(width) - 1)
    vv = np.clip(vv, 0, int(height) - 1)
    pixels = vv.astype(np.int64) * int(width) + uu
    min_depth = np.full(int(width * height), np.inf, dtype=np.float32)
    np.minimum.at(min_depth, pixels, depth[indices].astype(np.float32))
    visible = depth[indices] <= min_depth[pixels] * (1.0 + tolerance)
    return indices[visible]


def colorize_gaussians_for_supersplat(vertex, target_selector):
    names = vertex.dtype.names
    if all(name in names for name in ["f_dc_0", "f_dc_1", "f_dc_2"]):
        building_fdc = (TARGET_RGB.astype(np.float32) / 255.0 - 0.5) / SH_C0
        background_fdc = (BACKGROUND_TINT.astype(np.float32) / 255.0 - 0.5) / SH_C0
        vertex["f_dc_0"][:] = background_fdc[0]
        vertex["f_dc_1"][:] = background_fdc[1]
        vertex["f_dc_2"][:] = background_fdc[2]
        vertex["f_dc_0"][target_selector] = building_fdc[0]
        vertex["f_dc_1"][target_selector] = building_fdc[1]
        vertex["f_dc_2"][target_selector] = building_fdc[2]
        for name in names:
            if name.startswith("f_rest_"):
                vertex[name] = 0.0
    elif all(name in names for name in ["red", "green", "blue"]):
        vertex["red"][:] = BACKGROUND_TINT[0]
        vertex["green"][:] = BACKGROUND_TINT[1]
        vertex["blue"][:] = BACKGROUND_TINT[2]
        vertex["red"][target_selector] = TARGET_RGB[0]
        vertex["green"][target_selector] = TARGET_RGB[1]
        vertex["blue"][target_selector] = TARGET_RGB[2]
    else:
        raise RuntimeError("3DGS PLY has neither SH color nor RGB fields.")
    return vertex


def write_overlay(image_path, mask, projected_pixels, out_path, center_xyz, count):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    building = mask == TARGET_LABEL_ID
    tint = np.zeros_like(image)
    tint[building] = (35, 40, 255)
    overlay = cv2.addWeighted(image, 0.72, tint, 0.28, 0.0)
    if len(projected_pixels):
        step = max(1, len(projected_pixels) // 4000)
        for u, v in projected_pixels[::step]:
            cv2.circle(overlay, (int(u), int(v)), 1, (0, 255, 255), -1)
    text = f"{TARGET_NAME} 3D center: x={center_xyz[0]:.2f}, y={center_xyz[1]:.2f}, z={center_xyz[2]:.2f}; points={count}"
    cv2.rectangle(overlay, (20, 20), (min(overlay.shape[1] - 20, 1040), 62), (0, 0, 0), -1)
    cv2.putText(overlay, text, (32, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), overlay)


def main():
    config = load_config()
    out_dir = outputs_dir() / "single_building_localization"
    out_dir.mkdir(parents=True, exist_ok=True)

    cameras, images = load_colmap_model()
    image = choose_test_image(images)
    camera = cameras[image.camera_id]
    image_path = find_image_file(image.name)
    mask, mask_path = ensure_target_mask(image_path, image.name, config)
    if mask.shape[:2] != (camera.height, camera.width):
        mask = cv2.resize(mask, (camera.width, camera.height), interpolation=cv2.INTER_NEAREST)

    gs_path = latest_3dgs_ply()
    _, vertex, xyz = read_gaussian_vertices(gs_path)
    u, v, depth, valid = project_points(xyz, image, camera)
    visible = visible_points_by_depth(u, v, depth, valid, camera.width, camera.height)
    uu = np.rint(u[visible]).astype(np.int32)
    vv = np.rint(v[visible]).astype(np.int32)
    uu = np.clip(uu, 0, mask.shape[1] - 1)
    vv = np.clip(vv, 0, mask.shape[0] - 1)
    building_visible = visible[mask[vv, uu] == TARGET_LABEL_ID]
    if len(building_visible) == 0:
        raise RuntimeError(f"No visible 3DGS points projected into {TARGET_NAME} mask for {image.name}.")

    building_selector = np.zeros(len(xyz), dtype=bool)
    building_selector[building_visible] = True
    center = xyz[building_visible].mean(axis=0)
    bounds_min = xyz[building_visible].min(axis=0)
    bounds_max = xyz[building_visible].max(axis=0)

    colorized = colorize_gaussians_for_supersplat(vertex, building_selector)
    supersplat_path = out_dir / f"{TARGET_NAME}_highlight_supersplat_3dgs.ply"
    PlyData([PlyElement.describe(colorized, "vertex")], text=False).write(str(supersplat_path))

    projected_pixels = np.column_stack([u[building_visible], v[building_visible]])
    overlay_path = out_dir / f"{Path(image.name).stem}_{TARGET_NAME}_localization_overlay.jpg"
    write_overlay(image_path, mask, projected_pixels, overlay_path, center, len(building_visible))

    summary = {
        "test_image": image.name,
        "image_path": str(image_path),
        "mask_path": str(mask_path),
        "overlay_path": str(overlay_path),
        "source_3dgs_ply": str(gs_path),
        "supersplat_ply": str(supersplat_path),
        "target_label": TARGET_NAME,
        "target_point_count": int(len(building_visible)),
        "target_center_xyz_colmap": [float(value) for value in center],
        "target_bounds_min_xyz_colmap": [float(value) for value in bounds_min],
        "target_bounds_max_xyz_colmap": [float(value) for value in bounds_max],
        "note": "Coordinates are in COLMAP/3DGS relative world units unless external scale is supplied.",
    }
    summary_path = out_dir / "building_localization_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    instructions = out_dir / "OPEN_IN_SUPERSPLAT.txt"
    instructions.write_text(
        "\n".join([
            "Open https://superspl.at/editor",
            "Drag and drop this highlighted Gaussian Splat PLY:",
            str(supersplat_path),
            "",
            "Color legend:",
            f"green = {TARGET_NAME} selected from the test monocular image",
            "gray = other Gaussian points",
        ]),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
