"""Ambulance classification and consecutive-frame confirmation logic.

IMPORTANT:
    Standard COCO YOLO models do NOT include an 'ambulance' class.
    This module NEVER classifies ordinary cars, buses, or trucks as ambulances.
    Ambulance classification is enabled ONLY when a validated custom-trained
    YOLO model containing an explicit 'ambulance' class is loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import (
    AMBULANCE_CONFIDENCE_THRESHOLD,
    COOLDOWN_FRAMES_AFTER_EVENT,
    CONFIRM_CONSECUTIVE_FRAMES,
    CUSTOM_AMBULANCE_CLASS_NAMES,
    CUSTOM_AMBULANCE_MODEL_PATH,
    DEVICE,
    IMAGE_SIZE,
)


@dataclass
class AmbulanceDetection:
    """Represents a single-frame detection from a validated ambulance classifier."""

    label: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]


@dataclass
class ConfirmationStatus:
    """Separates raw detection status from the emergency activation decision."""

    detection_status: str          # "NONE" | "CANDIDATE_AMBULANCE" | "AMBULANCE_CONFIRMED"
    emergency_decision: str        # "NO_ACTION" | "READY_FOR_CONTROLLER_REVIEW"
    consecutive_hits: int
    trigger_event: bool
    best_detection: AmbulanceDetection | None = None


class AmbulanceClassifier:
    """Wrapper around an optional custom-trained YOLO ambulance classifier."""

    def __init__(
        self,
        model_path: Path | None = CUSTOM_AMBULANCE_MODEL_PATH,
        confidence_threshold: float = AMBULANCE_CONFIDENCE_THRESHOLD,
        device: str = DEVICE,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self.confidence_threshold = float(confidence_threshold)
        self.device = device
        self.model: Any = None
        self.available: bool = False
        self.unavailable_reason: str = ""

        self._try_load_model()

    def _try_load_model(self) -> None:
        if self.model_path is None or not self.model_path.is_file():
            self.available = False
            self.unavailable_reason = (
                f"Custom ambulance model not found at {self.model_path}. "
                "Standard COCO YOLO models do not include an 'ambulance' class."
            )
            return

        from ultralytics import YOLO

        model = YOLO(str(self.model_path))
        names = {str(v).strip().lower() for v in model.names.values()}
        if not (names & CUSTOM_AMBULANCE_CLASS_NAMES):
            self.available = False
            self.unavailable_reason = (
                f"Model at {self.model_path} does not expose an 'ambulance' class "
                f"(found classes: {sorted(names)})."
            )
            return

        self.model = model
        self.available = True
        self.unavailable_reason = ""

    def classify_frame(self, frame_bgr: Any) -> list[AmbulanceDetection]:
        """Run custom ambulance model on a BGR frame.

        Returns an empty list if no validated custom ambulance model is loaded.
        """
        if not self.available or self.model is None:
            return []

        results = self.model.predict(
            source=frame_bgr,
            conf=self.confidence_threshold,
            imgsz=self.IMAGE_SIZE if hasattr(self, "IMAGE_SIZE") else IMAGE_SIZE,
            device=self.device,
            verbose=False,
        )
        detections: list[AmbulanceDetection] = []
        for r in results:
            names = r.names
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label = str(names[cls_id]).strip().lower()
                conf = float(box.conf[0])
                if label in CUSTOM_AMBULANCE_CLASS_NAMES and conf >= self.confidence_threshold:
                    x1, y1, x2, y2 = (int(round(v)) for v in box.xyxy[0].tolist())
                    detections.append(
                        AmbulanceDetection(label=label, confidence=conf, bbox_xyxy=(x1, y1, x2, y2))
                    )
        return detections


class AmbulanceConfirmationTracker:
    """Prevents single-frame false positives by requiring consecutive detections."""

    def __init__(
        self,
        required_frames: int = CONFIRM_CONSECUTIVE_FRAMES,
        confidence_threshold: float = AMBULANCE_CONFIDENCE_THRESHOLD,
        cooldown_frames: int = COOLDOWN_FRAMES_AFTER_EVENT,
    ) -> None:
        self.required_frames = max(1, int(required_frames))
        self.confidence_threshold = float(confidence_threshold)
        self.cooldown_frames = max(0, int(cooldown_frames))
        self._consecutive_hits = 0
        self._cooldown_remaining = 0

    def reset(self) -> None:
        self._consecutive_hits = 0
        self._cooldown_remaining = 0

    def update(self, detections: list[AmbulanceDetection]) -> ConfirmationStatus:
        """Update tracker state with ambulance detections from the current frame."""
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

        valid = [d for d in detections if d.confidence >= self.confidence_threshold]
        if not valid:
            self._consecutive_hits = 0
            return ConfirmationStatus(
                detection_status="NONE",
                emergency_decision="NO_ACTION",
                consecutive_hits=0,
                trigger_event=False,
                best_detection=None,
            )

        best = max(valid, key=lambda d: d.confidence)
        self._consecutive_hits += 1

        if self._consecutive_hits >= self.required_frames:
            should_trigger = self._cooldown_remaining == 0
            if should_trigger:
                self._cooldown_remaining = self.cooldown_frames
            return ConfirmationStatus(
                detection_status="AMBULANCE_CONFIRMED",
                emergency_decision="READY_FOR_CONTROLLER_REVIEW",
                consecutive_hits=self._consecutive_hits,
                trigger_event=should_trigger,
                best_detection=best,
            )

        return ConfirmationStatus(
            detection_status="CANDIDATE_AMBULANCE",
            emergency_decision="NO_ACTION",
            consecutive_hits=self._consecutive_hits,
            trigger_event=False,
            best_detection=best,
        )
