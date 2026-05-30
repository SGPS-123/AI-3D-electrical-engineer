from pathlib import Path
import subprocess

from common import load_config, outputs_dir, scene_dir


def main():
    config = load_config()
    gs_repo = Path(config["gaussian_splatting_repo"])
    python = Path(config["python_exe"])
    scene = scene_dir()
    model_dir = outputs_dir() / "3dgs_model"
    model_dir.mkdir(parents=True, exist_ok=True)

    sparse = scene / "sparse" / "0"
    if not (sparse / "points3D.bin").exists():
        raise RuntimeError("Run 01_run_colmap.py first.")

    iterations = int(config.get("gs_iterations", 1000))
    resolution = int(config.get("gs_resolution", -1))
    save_iterations = sorted({1000, max(1000, iterations // 2), iterations})
    cmd = [
        str(python),
        str(gs_repo / "train.py"),
        "-s",
        str(scene),
        "-m",
        str(model_dir),
        "--iterations",
        str(iterations),
        "-r",
        str(resolution),
        "--test_iterations",
        "-1",
        "--save_iterations",
        *[str(i) for i in save_iterations],
        "--quiet",
    ]
    print("Running 3DGS training:")
    print(" ".join(f'"{x}"' if " " in x else x for x in cmd))
    subprocess.check_call(cmd, cwd=str(gs_repo))

    pointclouds = sorted((model_dir / "point_cloud").glob("iteration_*/point_cloud.ply"))
    if not pointclouds:
        raise RuntimeError("3DGS did not produce point_cloud.ply")
    print("3DGS point cloud ready:")
    print(f"  {pointclouds[-1]}")


if __name__ == "__main__":
    main()
