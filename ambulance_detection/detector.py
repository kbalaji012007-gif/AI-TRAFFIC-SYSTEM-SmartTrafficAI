"""YOLO-based vehicle detector with optional custom ambulance classifier hook."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ambulance_classifier import AmbulanceClassifier, AmbulanceDetection
from config import (
    COCO_VEHICLE_CLASSES,
    CUSTOM_AMBULANCE_MODEL_PATH,
    DEVICE,
    IMAGE_SIZE,
    VEHICLE_CONFIDENCE_THRESHOLD,
    VEHICLE_MODEL_PATH,
)


@dataclass
class VehicleDetection:
    """Single detected vehicle bounding box from YOLO."""

    class_id: int
    label: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]


class VehicleDetector:
    """Detects general traffic vehicles using Ultralytics YOLO on CPU.

    Does NOT pretend COCO vehicles are ambulances. Ambulance-specific detection
    delegates strictly to `AmbulanceClassifier` (custom-trained model only).
    """

    def __init__(
        self,
        model_path: str | Path = VEHICLE_MODEL_PATH,
        confidence_threshold: float = VEHICLE_CONFIDENCE_THRESHOLD,
        device: str = DEVICE,
        imgsz: int = IMAGE_SIZE,
        ambulance_model_path: Path | None = CUSTOM_AMBULANCE_MODEL_PATH,
        allow_download: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = float(confidence_threshold)
        self.device = device
        self.imgsz = int(imgsz)
        self.allow_download = allow_download

        self.model: Any = None
        self.model_loaded: bool = False
        self.load_message: str = ""

        self._load_vehicle_model()
        self.ambulance_classifier = AmbulanceClassifier(
            model_path=ambulance_model_path,
            device=device,
        )

    def _load_vehicle_model(self) -> None:
        if not self.model_path.is_file() and not self.allow_download:
            self.model_loaded = False
            self.load_message = (
                f"Pretrained vehicle model not found at {self.model_path}. "
                "Pass allow_download=True (or place yolo11n.pt in models/) to enable YOLO inference."
            )
            return

        from ultralytics import YOLO

        self.model = YOLO(str(self.model_path))
        self.model_loaded = True
        self.load_message = f"Loaded YOLO model: {self.model_path}"

    def detect_vehicles(self, frame_bgr: np.ndarray) -> list[VehicleDetection]:
        """Run YOLO vehicle detection on a BGR OpenCV frame."""
        if not self.model_loaded or self.model is None:
            raise RuntimeError(self.load_message)

        results = self.model.predict(
            source=frame_bgr,
            conf=self.confidence_threshold,
            classes=list(COCO_VEHICLE_CLASSES.keys()),
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        detections: list[VehicleDetection] = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                if cls_id not in COCO_VEHICLE_CLASSES or conf < self.confidence_threshold:
                    continue
                x1, y1, x2, y2 = (int(round(v)) for v in box.xyxy[0].tolist())
                detections.append(
                    VehicleDetection(
                        class_id=cls_id,
                        label=COCO_VEHICLE_CLASSES[cls_id],
                        confidence=conf,
                        bbox_xyxy=(x1, y1, x2, y2),
                    )
                )
        return detections

    def detect_ambulances(self, frame_bgr: np.ndarray) -> list[AmbulanceDetection]:
        """Delegate strictly to the validated custom ambulance classifier."""
        return self.ambulance_classifier.classify_frame(frame_bgr)

    @staticmethod
    def draw_annotations(
        frame_bgr: np.ndarray,
        vehicles: list[VehicleDetection],
        ambulances: list[AmbulanceDetection],
        status_text: str = "STATUS: MONITORING",
    ) -> np.ndarray:
        """Draw bounding boxes, labels, confidence scores, and status banner."""
        annotated = frame_bgr.copy()

        # Draw general vehicles in blue/green
        for det in vehicles:
            x1, y1, x2, y2 = det.bbox_xyxy
            color = (255, 165, 0)  # BGR: cyan-ish orange/blue distinction
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"{det.label} {det.confidence:.2f}"
            cv2.putText(
                annotated,
                label,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

        # Draw confirmed/candidate ambulance boxes in red
        for amb in ambulances:
            x1, y1, x2, y2 = amb.bbox_xyxy
            color = (0, 0, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            label = f"AMBULANCE {amb.confidence:.2f}"
            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
            )

        # Status overlay banner
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 34), (20, 20, 20), -1)
        banner_color = (0, 0, 255) if "CONFIRMED" in status_text else (0, 255, 0)
        cv2.putText(
            annotated,
            status_text,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            banner_color,
            2,
        )
        return annotated
