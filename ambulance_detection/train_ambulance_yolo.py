"""Template script for training a custom YOLO ambulance detector (CPU-ready).

IMPORTANT: This script has NOT been executed yet because no labeled ambulance
dataset is currently present in `datasets/images/train/`.
"""

from __future__ import annotations

from pathlib import Path

from config import DATASETS_DIR, DEVICE, IMAGE_SIZE, MODELS_DIR

DATA_YAML = DATASETS_DIR / "data.yaml"
TRAIN_IMAGES_DIR = DATASETS_DIR / "images" / "train"
VAL_IMAGES_DIR = DATASETS_DIR / "images" / "val"
BASE_MODEL = MODELS_DIR / "yolo11n.pt"


def count_images(folder: Path) -> int:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in exts)


def main() -> None:
    n_train = count_images(TRAIN_IMAGES_DIR)
    n_val = count_images(VAL_IMAGES_DIR)
    print(f"Dataset check: train={n_train} images, val={n_val} images")

    if n_train == 0 or n_val == 0:
        print(
            "\n[NOT READY] No custom ambulance dataset found.\n"
            f"Add labeled images to:\n  - {TRAIN_IMAGES_DIR}\n  - {VAL_IMAGES_DIR}\n"
            "and matching YOLO .txt labels in labels/train and labels/val.\n"
            "See README.md for recommended dataset sources."
        )
        return

    from ultralytics import YOLO

    model = YOLO(str(BASE_MODEL) if BASE_MODEL.is_file() else "yolo11n.pt")
    results = model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=IMAGE_SIZE,
        batch=8,
        device=DEVICE,
        project=str(MODELS_DIR),
        name="ambulance_train",
    )
    print("Training complete. Copy the best weights to:", MODELS_DIR / "ambulance_best.pt")
    return results


if __name__ == "__main__":
    main()
