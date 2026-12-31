"""Configuration for the Stage 4 AI Ambulance Detection module."""

from __future__ import annotations

from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent

MODELS_DIR = MODULE_DIR / "models"
DATASETS_DIR = MODULE_DIR / "datasets"
TEST_VIDEOS_DIR = MODULE_DIR / "test_videos"
RESULTS_DIR = MODULE_DIR / "detection_results"

# Pretrained COCO model for general vehicle detection (NOT an ambulance classifier).
# Placed in models/ once downloaded/approved by the user.
VEHICLE_MODEL_NAME = "yolo11n.pt"
VEHICLE_MODEL_PATH = MODELS_DIR / VEHICLE_MODEL_NAME

# Future custom-trained YOLO model that includes a dedicated 'ambulance' class.
CUSTOM_AMBULANCE_MODEL_PATH = MODELS_DIR / "ambulance_best.pt"
CUSTOM_AMBULANCE_CLASS_NAMES = {"ambulance"}

# COCO vehicle class IDs relevant to traffic monitoring
COCO_VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Inference settings (CPU-friendly for Dell Latitude 7400 i7 8th Gen)
DEVICE = "cpu"
IMAGE_SIZE = 640

# Confidence thresholds
VEHICLE_CONFIDENCE_THRESHOLD = 0.35
AMBULANCE_CONFIDENCE_THRESHOLD = 0.60

# Consecutive-frame confirmation to avoid false emergency alerts
CONFIRM_CONSECUTIVE_FRAMES = 3
COOLDOWN_FRAMES_AFTER_EVENT = 30
