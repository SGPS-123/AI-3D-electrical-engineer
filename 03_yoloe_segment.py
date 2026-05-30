from pathlib import Path
import json
import shutil

import cv2
import numpy as np
from ultralytics import YOLOE

from common import ROOT, class_maps, load_config, outputs_dir, scene_dir


def main():
    config = load_config()
    names, cn_names, colors_rgb, prompt_names = class_maps(config)
    images_dir = scene_dir() / "images"
    if not images_dir.exists():
        raise RuntimeError("Run 01_run_colmap.py first. Expected undistorted images.")

    mask_dir = outputs_dir() / "masks"
    if mask_dir.exists():
        shutil.rmtree(mask_dir)
    mask_dir.mkdir(parents=True, exist_ok=True)

    model_path = ROOT / config["yolo_model"]
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    model = YOLOE(str(model_path))
    model.set_classes(prompt_names, model.get_text_pe(prompt_names))

    image_paths = sorted(
        p for p in images_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {images_dir}")

    summary = {
        "classes": {str(k): cn_names[k] for k in names},
        "images": {},
    }

    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        h, w = image.shape[:2]
        label_mask = np.zeros((h, w), dtype=np.uint8)

        result = model.predict(
            source=str(image_path),
            imgsz=int(config.get("yolo_imgsz", 960)),
            conf=float(config.get("yolo_conf", 0.05)),
            iou=0.45,
            verbose=False,
        )[0]

        detections = []
        if result.masks is not None and result.boxes is not None and len(result.boxes) > 0:
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            confidences = result.boxes.conf.cpu().numpy()
            masks = result.masks.data.cpu().numpy()
            for idx in np.argsort(confidences):
                cls_idx = int(class_ids[idx])
                local_id = cls_idx + 1
                if local_id not in names:
                    continue
                mask = cv2.resize(masks[idx], (w, h), interpolation=cv2.INTER_NEAREST)
                label_mask[mask > 0.5] = local_id
                detections.append({
                    "class_id": local_id,
                    "class": names[local_id],
                    "cn": cn_names[local_id],
                    "confidence": float(confidences[idx]),
                })

        visual = np.zeros_like(image)
        visual[:] = (70, 70, 70)
        for label_id, rgb in colors_rgb.items():
            selector = label_mask == label_id
            if not np.any(selector):
                continue
            bgr = (rgb[2], rgb[1], rgb[0])
            visual[selector] = bgr
        overlay = cv2.addWeighted(image, 0.68, visual, 0.32, 0.0)

        stem = image_path.stem
        cv2.imwrite(str(mask_dir / f"{stem}_mask.png"), label_mask)
        cv2.imwrite(str(mask_dir / f"{stem}_overlay.jpg"), overlay)
        cv2.imwrite(str(mask_dir / f"{stem}_visual.png"), visual)

        counts = {
            names[label_id]: int((label_mask == label_id).sum())
            for label_id in names
        }
        summary["images"][image_path.name] = {
            "mask": str(mask_dir / f"{stem}_mask.png"),
            "overlay": str(mask_dir / f"{stem}_overlay.jpg"),
            "detections": detections,
            "pixel_counts": counts,
        }
        print(f"{image_path.name}: {counts}")

    (outputs_dir() / "yoloe_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"YOLOE masks written to: {mask_dir}")


if __name__ == "__main__":
    main()
