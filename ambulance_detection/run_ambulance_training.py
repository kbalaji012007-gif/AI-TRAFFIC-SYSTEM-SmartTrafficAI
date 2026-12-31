"""Train and evaluate YOLO11n on the cleaned single-class ambulance dataset.

Uses the exact approved configuration:
    - Model: models/yolo11n.pt
    - Dataset: datasets/roboflow_ambulance_v1_clean/data.yaml (nc=1: ambulance)
    - Epochs: 30, imgsz: 416, batch: 4, device: cpu, workers: 2, patience: 10, cache: False
    - Outputs: training_runs/ambulance_yolo11n/
    - Best weights copied to: models/ambulance_best.pt
"""

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

import yaml
from ultralytics import YOLO

MODULE_DIR = Path(__file__).resolve().parent
DATA_YAML = MODULE_DIR / "datasets" / "roboflow_ambulance_v1_clean" / "data.yaml"
BASE_MODEL = MODULE_DIR / "models" / "yolo11n.pt"
BEST_DEST = MODULE_DIR / "models" / "ambulance_best.pt"
RUNS_PROJECT = MODULE_DIR / "training_runs"
RUN_NAME = "ambulance_yolo11n"
RUN_DIR = RUNS_PROJECT / RUN_NAME
SUMMARY_JSON = RUN_DIR / "training_and_eval_summary.json"


def verify_dataset() -> None:
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"data.yaml not found: {DATA_YAML}")
    cfg = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    if cfg.get("nc") != 1 or cfg.get("names") != {0: "ambulance"}:
        raise ValueError(f"Expected single class {{0: 'ambulance'}}, got nc={cfg.get('nc')}, names={cfg.get('names')}")
    root = Path(cfg["path"])
    for key in ("train", "val", "test"):
        split_dir = root / cfg[key]
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split folder missing: {split_dir}")
        count = sum(1 for p in split_dir.iterdir() if p.is_file())
        print(f"Verified {key:5s}: {count} images ({split_dir})")


def find_best_epoch(results_csv: Path) -> tuple[int | None, dict[str, float]]:
    if not results_csv.is_file():
        return None, {}
    best_ep = None
    best_map50_95 = -1.0
    best_row: dict[str, float] = {}
    with results_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cleaned = {k.strip(): v.strip() for k, v in row.items()}
            try:
                ep = int(float(cleaned["epoch"]))
                m5095 = float(cleaned.get("metrics/mAP50-95(B)", "0"))
            except (KeyError, ValueError):
                continue
            if m5095 > best_map50_95:
                best_map50_95 = m5095
                best_ep = ep
                best_row = {
                    "precision": float(cleaned.get("metrics/precision(B)", "0")),
                    "recall": float(cleaned.get("metrics/recall(B)", "0")),
                    "mAP50": float(cleaned.get("metrics/mAP50(B)", "0")),
                    "mAP50_95": m5095,
                }
    return best_ep, best_row


def main() -> None:
    print("=== Pre-flight Dataset Verification ===")
    verify_dataset()

    if not BASE_MODEL.is_file():
        raise FileNotFoundError(f"Base model not found: {BASE_MODEL}")

    RUNS_PROJECT.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Starting YOLO11n Training (CPU, 30 epochs, imgsz=416, batch=4) ===")
    t0 = time.time()
    model = YOLO(str(BASE_MODEL))
    model.train(
        data=str(DATA_YAML),
        epochs=30,
        imgsz=416,
        batch=4,
        device="cpu",
        workers=2,
        patience=10,
        cache=False,
        project=str(RUNS_PROJECT),
        name=RUN_NAME,
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    train_duration = time.time() - t0
    print(f"\nTraining finished in {train_duration:.1f}s ({train_duration/60:.2f} min).")

    best_pt = RUN_DIR / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Expected best weights not found: {best_pt}")

    shutil.copy2(best_pt, BEST_DEST)
    print(f"Copied best weights to: {BEST_DEST}")

    best_ep, best_val_row = find_best_epoch(RUN_DIR / "results.csv")

    print("\n=== Evaluating best weights on VALIDATION split ===")
    eval_model = YOLO(str(BEST_DEST))
    val_metrics = eval_model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=416,
        batch=4,
        device="cpu",
        workers=2,
        project=str(RUNS_PROJECT),
        name=f"{RUN_NAME}_val",
        exist_ok=True,
        plots=True,
    )

    print("\n=== Evaluating best weights on UNTOUCHED TEST split ===")
    test_metrics = eval_model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=416,
        batch=4,
        device="cpu",
        workers=2,
        project=str(RUNS_PROJECT),
        name=f"{RUN_NAME}_test",
        exist_ok=True,
        plots=True,
    )

    print("\n=== Generating sample annotated predictions on test images ===")
    test_imgs = sorted((MODULE_DIR / "datasets" / "roboflow_ambulance_v1_clean" / "test" / "images").iterdir())
    sample_imgs = [str(p) for p in test_imgs[:12] if p.is_file()]
    pred_dir = RUN_DIR / "test_sample_predictions"
    if sample_imgs:
        eval_model.predict(
            source=sample_imgs,
            imgsz=416,
            conf=0.25,
            device="cpu",
            save=True,
            project=str(RUNS_PROJECT),
            name=f"{RUN_NAME}_test_samples",
            exist_ok=True,
        )

    summary = {
        "base_model": str(BASE_MODEL),
        "best_weights": str(BEST_DEST),
        "dataset": str(DATA_YAML),
        "settings": {
            "epochs": 30,
            "imgsz": 416,
            "batch": 4,
            "device": "cpu",
            "workers": 2,
            "patience": 10,
            "cache": False,
        },
        "training_duration_s": round(train_duration, 2),
        "training_duration_min": round(train_duration / 60.0, 2),
        "best_epoch": best_ep,
        "best_epoch_csv_metrics": best_val_row,
        "val_metrics": {
            "precision": round(float(val_metrics.box.mp), 4),
            "recall": round(float(val_metrics.box.mr), 4),
            "mAP50": round(float(val_metrics.box.map50), 4),
            "mAP50_95": round(float(val_metrics.box.map), 4),
        },
        "test_metrics": {
            "precision": round(float(test_metrics.box.mp), 4),
            "recall": round(float(test_metrics.box.mr), 4),
            "mAP50": round(float(test_metrics.box.map50), 4),
            "mAP50_95": round(float(test_metrics.box.map), 4),
        },
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TRAINING & EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
