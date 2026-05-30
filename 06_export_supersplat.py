from pathlib import Path
import shutil

import numpy as np
from plyfile import PlyData, PlyElement

from common import outputs_dir


SH_C0 = 0.28209479177387814

LABEL_RGB = {
    0: (0.55, 0.55, 0.55),  # background
    1: (1.00, 0.12, 0.10),  # building
    2: (0.10, 0.85, 0.20),  # tree
    3: (0.10, 0.35, 1.00),  # street
}


def latest_3dgs_ply():
    root = outputs_dir() / "3dgs_model" / "point_cloud"
    plys = sorted(root.glob("iteration_*/point_cloud.ply"))
    if not plys:
        raise RuntimeError("No 3DGS point_cloud.ply found.")
    return plys[-1]


def rgb_to_fdc(rgb):
    rgb = np.asarray(rgb, dtype=np.float32)
    return (rgb - 0.5) / SH_C0


def main():
    out_dir = outputs_dir() / "supersplat"
    out_dir.mkdir(parents=True, exist_ok=True)

    src = latest_3dgs_ply()
    original_out = out_dir / "supersplat_original_3dgs.ply"
    shutil.copy2(src, original_out)

    labels_ply = outputs_dir() / "labeled_3dgs_points.ply"
    if not labels_ply.exists():
        raise RuntimeError("Run 04_label_pointcloud.py first.")

    gs = PlyData.read(str(src))
    vertex = gs["vertex"].data.copy()
    labels = PlyData.read(str(labels_ply))["vertex"].data["label"]
    if len(labels) != len(vertex):
        raise RuntimeError("Label count does not match 3DGS Gaussian count.")

    # SuperSplat reads Gaussian SH color from f_dc_*; keep scale, rotation and
    # opacity intact so the file remains a valid Gaussian Splat PLY.
    for label, rgb in LABEL_RGB.items():
        selector = labels == label
        if not np.any(selector):
            continue
        fdc = rgb_to_fdc(rgb)
        vertex["f_dc_0"][selector] = fdc[0]
        vertex["f_dc_1"][selector] = fdc[1]
        vertex["f_dc_2"][selector] = fdc[2]

    if any(name.startswith("f_rest_") for name in vertex.dtype.names):
        for name in vertex.dtype.names:
            if name.startswith("f_rest_"):
                vertex[name] = 0.0

    colorized_out = out_dir / "supersplat_labeled_3dgs_colorized.ply"
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(str(colorized_out))

    instructions = out_dir / "OPEN_IN_SUPERSPLAT.txt"
    instructions.write_text(
        "\n".join([
            "Open https://superspl.at/editor",
            "Use File > Import, or drag and drop one of these files into the browser:",
            f"1. {original_out}",
            f"2. {colorized_out}",
            "",
            "Color legend for the labeled file:",
            "gray = background",
            "red = building",
            "green = tree",
            "blue = street",
        ]),
        encoding="utf-8",
    )

    print(f"SuperSplat original: {original_out}")
    print(f"SuperSplat labeled:  {colorized_out}")
    print(f"Instructions:        {instructions}")


if __name__ == "__main__":
    main()
