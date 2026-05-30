from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

from common import outputs_dir


def main():
    src = outputs_dir() / "supersplat" / "supersplat_labeled_3dgs_colorized.ply"
    if not src.exists():
        raise RuntimeError("Run 06_export_supersplat.py first.")

    ply = PlyData.read(str(src))
    vertex = ply["vertex"].data
    max_gaussians = 700_000
    if len(vertex) <= max_gaussians:
        selected = vertex
    else:
        # 3DGS stores opacity in logit-like space. Higher values are more visible,
        # so keeping the top subset gives a much smaller file that still shows the scene.
        order = np.argpartition(vertex["opacity"], -max_gaussians)[-max_gaussians:]
        selected = vertex[order]

    out = outputs_dir() / "supersplat" / "supersplat_labeled_3dgs_colorized_lite_700k.ply"
    PlyData([PlyElement.describe(selected, "vertex")], text=False).write(str(out))
    print(f"Lite SuperSplat file: {out}")
    print(f"Gaussians: {len(selected)} / {len(vertex)}")


if __name__ == "__main__":
    main()
