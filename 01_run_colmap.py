from pathlib import Path
import shutil
import subprocess

from common import load_config, scene_dir


def main():
    config = load_config()
    gs_repo = Path(config["gaussian_splatting_repo"])
    colmap = Path(config["colmap_exe"])
    python = Path(config["python_exe"])
    scene = scene_dir()

    if not colmap.exists():
        raise FileNotFoundError(colmap)
    if not (scene / "input").exists():
        raise RuntimeError("Run 00_prepare_scene.py first.")

    distorted = scene / "distorted"
    database = distorted / "database.db"
    sparse_distorted = distorted / "sparse"
    for path in [database, sparse_distorted, scene / "sparse", scene / "images"]:
        if path.is_file():
            path.unlink()
        elif path.exists():
            shutil.rmtree(path)
    sparse_distorted.mkdir(parents=True, exist_ok=True)

    use_gpu = "1" if bool(config.get("use_colmap_gpu", True)) else "0"
    cmds = [
        [
            str(colmap),
            "feature_extractor",
            "--database_path",
            str(database),
            "--image_path",
            str(scene / "input"),
            "--ImageReader.single_camera",
            "1",
            "--ImageReader.camera_model",
            str(config.get("camera_model", "OPENCV")),
            "--FeatureExtraction.use_gpu",
            use_gpu,
        ],
        [
            str(colmap),
            "exhaustive_matcher",
            "--database_path",
            str(database),
            "--FeatureMatching.use_gpu",
            use_gpu,
        ],
        [
            str(colmap),
            "mapper",
            "--database_path",
            str(database),
            "--image_path",
            str(scene / "input"),
            "--output_path",
            str(sparse_distorted),
            "--Mapper.ba_global_function_tolerance",
            "0.000001",
        ],
        [
            str(colmap),
            "image_undistorter",
            "--image_path",
            str(scene / "input"),
            "--input_path",
            str(sparse_distorted / "0"),
            "--output_path",
            str(scene),
            "--output_type",
            "COLMAP",
        ],
    ]

    print("Running COLMAP with COLMAP 4.x compatible options:")
    for cmd in cmds:
        print(" ".join(f'"{x}"' if " " in x else x for x in cmd))
        subprocess.check_call(cmd, cwd=str(gs_repo))

    # Keep the 3DGS-expected sparse/0 layout.
    sparse = scene / "sparse"
    files = [p for p in sparse.iterdir() if p.name != "0"]
    target = sparse / "0"
    target.mkdir(exist_ok=True)
    for path in files:
        shutil.move(str(path), str(target / path.name))

    sparse = scene / "sparse" / "0"
    required = ["cameras.bin", "images.bin", "points3D.bin"]
    missing = [name for name in required if not (sparse / name).exists()]
    if missing:
        raise RuntimeError(f"COLMAP did not create expected files: {missing}")

    print("COLMAP scene ready:")
    print(f"  undistorted images: {scene / 'images'}")
    print(f"  sparse model: {sparse}")


if __name__ == "__main__":
    main()
