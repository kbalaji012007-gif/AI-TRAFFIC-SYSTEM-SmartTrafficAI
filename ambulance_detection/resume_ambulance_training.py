"""Resume interrupted YOLO11n ambulance training cleanly from weights/last.pt.

Preserves exact approved configuration (epochs=30, imgsz=416, batch=4, device=cpu,
workers=2, patience=10, cache=False) and finishes evaluation on both val and
untouched test splits, then copies best.pt -> models/ambulance_best.pt.
"""

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

from ultralytics import YOLO

MODULE_DIR = Path(__file__).resolve().parent
DATA_YAML = MODULE_DIR / "datasets" / "roboflow_ambulance_v1_clean" / "data.yaml"
BEST_DEST = MODULE_DIR / "models" / "ambulance_best.pt"
RUNS_PROJECT = MODULE_DIR / "training_runs"
RUN_NAME = "ambulance_yolo11n"
RUN_DIR = RUNS_PROJECT / RUN_NAME
LAST_PT = RUN_DIR / "weights" / "last.pt"
BEST_PT = RUN_DIR / "weights" / "best.pt"
SUMMARY_JSON = RUN_DIR / "training_and_eval_summary.json"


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
    if not LAST_PT.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {LAST_PT}")

    print(f"=== Resuming YOLO11n Training from {LAST_PT} ===")
    t0 = time.time()
    model = YOLO(str(LAST_PT))
    model.train(resume=True)
    resumed_duration = time.time() - t0
    print(f"\nResumed training finished in {resumed_duration:.1f}s ({resumed_duration/60:.2f} min).")

    if not BEST_PT.is_file():
        raise FileNotFoundError(f"Expected best weights not found: {BEST_PT}")

    shutil.copy2(BEST_PT, BEST_DEST)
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
    test_imgs = sorted(
        (MODULE_DIR / "datasets" / "roboflow_ambulance_v1_clean" / "test" / "images").iterdir()
    )
    sample_imgs = [str(p) for p in test_imgs[:12] if p.is_file()]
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
        "best_weights": str(BEST_DEST),
        "dataset": str(DATA_YAML),
        "resumed_from_checkpoint": str(LAST_PT),
        "resumed_duration_s": round(resumed_duration, 2),
        "resumed_duration_min": round(resumed_duration / 60.0, 2),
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
