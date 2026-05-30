from pathlib import Path
import shutil

from common import load_config, scene_dir


def list_images(path):
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    return sorted([p for p in Path(path).iterdir() if p.is_file() and p.suffix in exts])


def main():
    config = load_config()
    src = Path(config["source_images"])
    if not src.exists():
        raise FileNotFoundError(src)

    images = list_images(src)
    if not images:
        raise RuntimeError(f"No images found in {src}")

    stride = max(1, int(config.get("image_stride", 1)))
    max_images = int(config.get("max_images", 0))
    selected = images[::stride]
    if max_images > 0:
        selected = selected[:max_images]

    scene = scene_dir()
    input_dir = scene / "input"
    if input_dir.exists():
        shutil.rmtree(input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)

    for img in selected:
        shutil.copy2(img, input_dir / img.name)

    print(f"Prepared COLMAP/3DGS scene:")
    print(f"  source images: {src}")
    print(f"  selected: {len(selected)} / {len(images)}")
    print(f"  input dir: {input_dir}")


if __name__ == "__main__":
    main()
