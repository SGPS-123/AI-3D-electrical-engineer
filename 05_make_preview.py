from pathlib import Path
import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
from plyfile import PlyData

from common import outputs_dir, scene_dir


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_ply_points(path, max_points=8000):
    vertex = PlyData.read(str(path))["vertex"].data
    xyz = np.column_stack([vertex["x"], vertex["y"], vertex["z"]]).astype(np.float32)
    rgb = np.column_stack([vertex["red"], vertex["green"], vertex["blue"]]).astype(np.float32) / 255.0
    labels = vertex["label"] if "label" in vertex.dtype.names else np.zeros(len(xyz), dtype=np.uint8)
    if len(xyz) > max_points:
        rng = np.random.default_rng(11)
        idx = rng.choice(len(xyz), max_points, replace=False)
        xyz = xyz[idx]
        rgb = rgb[idx]
        labels = labels[idx]
    return xyz, rgb, labels


def first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    raise RuntimeError("No candidate preview image found.")


def main():
    out = outputs_dir()
    images = sorted((scene_dir() / "images").glob("*"))
    first_img = first_existing([p for p in images if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    overlay = first_existing(sorted((out / "masks").glob("*_overlay.jpg")))
    mask_visual = first_existing(sorted((out / "masks").glob("*_visual.png")))
    dense_ply = out / "labeled_3dgs_points_colorized.ply"
    sparse_ply = out / "labeled_sparse_points_colorized.ply"
    summary_path = out / "label_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    dense_xyz, dense_rgb, _ = read_ply_points(dense_ply)
    sparse_xyz, sparse_rgb, _ = read_ply_points(sparse_ply)

    fig = plt.figure(figsize=(15, 9), dpi=140)

    ax = fig.add_subplot(2, 3, 1)
    ax.imshow(read_rgb(first_img))
    ax.set_title("COLMAP/3DGS Image")
    ax.axis("off")

    ax = fig.add_subplot(2, 3, 2)
    ax.imshow(read_rgb(mask_visual))
    ax.set_title("YOLOE Mask")
    ax.axis("off")

    ax = fig.add_subplot(2, 3, 3)
    ax.imshow(read_rgb(overlay))
    ax.set_title("YOLOE Overlay")
    ax.axis("off")

    ax = fig.add_subplot(2, 3, 4)
    ax.scatter(sparse_xyz[:, 0], sparse_xyz[:, 2], c=sparse_rgb, s=1, linewidths=0)
    ax.set_title("Sparse COLMAP Points")
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_aspect("equal", adjustable="box")

    ax = fig.add_subplot(2, 3, 5)
    ax.scatter(dense_xyz[:, 0], dense_xyz[:, 2], c=dense_rgb, s=0.6, linewidths=0)
    ax.set_title("3DGS Points - Top View")
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.set_aspect("equal", adjustable="box")

    ax = fig.add_subplot(2, 3, 6)
    counts_cn = summary.get("3dgs", {}).get("counts", {})
    text_counts = {
        "background": counts_cn.get("背景", 0),
        "building": counts_cn.get("楼宇", 0),
        "tree": counts_cn.get("树木", 0),
        "street": counts_cn.get("街道", 0),
    }
    text = json.dumps(text_counts, indent=2)
    ax.text(0.02, 0.98, text, va="top", ha="left", fontsize=12, family="monospace")
    ax.set_title("3DGS Label Counts")
    ax.axis("off")

    fig.tight_layout()
    preview = out / "result_preview.png"
    fig.savefig(preview)
    print(preview)


if __name__ == "__main__":
    main()
