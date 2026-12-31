"""Automated tests for Stage 4 ambulance_detection module.

Tests pipeline logic honestly without fabricating ambulance detections or
downloading large weights without permission:
  1. Config & COCO vehicle class mapping
  2. Model loading behavior (real YOLO if yolo11n.pt exists in models/)
  3. Ambulance classifier refuses to label COCO vehicles without custom model
  4. Confidence threshold filtering
  5. Consecutive-frame confirmation tracker (miss resets, cooldown prevents spam)
  6. Emergency event JSON schema (no fabricated direction/ambulance_id) & persistence
  7. Image processing & OpenCV annotation
  8. Video processing end-to-end on a temporary synthetic MP4
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ambulance_classifier import (
    AmbulanceClassifier,
    AmbulanceConfirmationTracker,
    AmbulanceDetection,
)
from config import (
    COCO_VEHICLE_CLASSES,
    CUSTOM_AMBULANCE_MODEL_PATH,
    VEHICLE_MODEL_PATH,
)
from detector import VehicleDetection, VehicleDetector
from emergency_event import EmergencyEvent, EmergencyEventLogger
from video_processor import VideoProcessor


class _StubVehicleDetector:
    """Lightweight test double used only when yolo11n.pt is not yet downloaded."""

    def __init__(self, vehicles=None, ambulances=None) -> None:
        self.model_loaded = True
        self.load_message = "stub detector (for unit testing without weights download)"
        self._vehicles = vehicles or []
        self._ambulances = ambulances or []
        self.ambulance_classifier = AmbulanceClassifier(model_path=None)

    def detect_vehicles(self, frame_bgr):
        return list(self._vehicles)

    def detect_ambulances(self, frame_bgr):
        return list(self._ambulances)

    @staticmethod
    def draw_annotations(frame_bgr, vehicles, ambulances, status_text=""):
        return VehicleDetector.draw_annotations(frame_bgr, vehicles, ambulances, status_text)


def test_config() -> None:
    assert set(COCO_VEHICLE_CLASSES.values()) == {"car", "motorcycle", "bus", "truck"}
    assert "ambulance" not in COCO_VEHICLE_CLASSES.values()
    print("[PASS] test_config")


def test_ambulance_classifier_unavailable() -> None:
    clf = AmbulanceClassifier(model_path=CUSTOM_AMBULANCE_MODEL_PATH)
    assert clf.available is False, "Expected unavailable since no custom ambulance model is trained yet"
    dummy = np.zeros((240, 320, 3), dtype=np.uint8)
    assert clf.classify_frame(dummy) == []
    print("[PASS] test_ambulance_classifier_unavailable (honestly refuses fake detections)")


def test_confidence_and_consecutive_frames() -> None:
    tracker = AmbulanceConfirmationTracker(
        required_frames=3, confidence_threshold=0.60, cooldown_frames=5
    )

    # Low confidence detection should be ignored
    s = tracker.update([AmbulanceDetection("ambulance", 0.40, (10, 10, 50, 50))])
    assert s.detection_status == "NONE" and not s.trigger_event and s.consecutive_hits == 0

    # Frame 1 high conf -> candidate, not confirmed
    s1 = tracker.update([AmbulanceDetection("ambulance", 0.85, (10, 10, 50, 50))])
    assert s1.detection_status == "CANDIDATE_AMBULANCE" and not s1.trigger_event and s1.emergency_decision == "NO_ACTION"

    # Miss resets consecutive counter
    sm = tracker.update([])
    assert sm.detection_status == "NONE" and sm.consecutive_hits == 0

    # 3 consecutive high-conf frames -> confirmed & triggers once
    s_a = tracker.update([AmbulanceDetection("ambulance", 0.82, (10, 10, 50, 50))])
    s_b = tracker.update([AmbulanceDetection("ambulance", 0.88, (10, 10, 50, 50))])
    s_c = tracker.update([AmbulanceDetection("ambulance", 0.91, (10, 10, 50, 50))])
    assert s_a.consecutive_hits == 1 and not s_a.trigger_event
    assert s_b.consecutive_hits == 2 and not s_b.trigger_event
    assert s_c.detection_status == "AMBULANCE_CONFIRMED"
    assert s_c.emergency_decision == "READY_FOR_CONTROLLER_REVIEW"
    assert s_c.trigger_event is True

    # Cooldown suppresses duplicate trigger on immediate next frame
    s_d = tracker.update([AmbulanceDetection("ambulance", 0.92, (10, 10, 50, 50))])
    assert s_d.detection_status == "AMBULANCE_CONFIRMED" and s_d.trigger_event is False
    print("[PASS] test_confidence_and_consecutive_frames")


def test_emergency_event_logging() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        logger = EmergencyEventLogger(Path(tmp))
        ev = EmergencyEvent(confidence=0.91, consecutive_frames=3, source="unit_test.mp4", frame_index=12)
        out_path = logger.log_event(ev)
        assert out_path.is_file()
        data = json.loads(out_path.read_text(encoding="utf-8"))
        assert data["event_type"] == "AMBULANCE_DETECTED"
        assert data["status"] == "EMERGENCY_DETECTED"
        assert data["controller_action"] == "PENDING_FUTURE_INTEGRATION"
        assert "direction" not in data, "Unknown direction must not be fabricated"
        assert "ambulance_id" not in data, "Unknown ambulance_id must not be fabricated"
        assert "timestamp_utc" in data
    print("[PASS] test_emergency_event_logging")


def test_image_and_video_processing() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        img_path = tmp_dir / "sample.png"
        vid_path = tmp_dir / "sample.mp4"

        # Create synthetic BGR frame & short 5-frame video
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        cv2.rectangle(frame, (80, 100), (180, 180), (40, 100, 200), -1)
        cv2.imwrite(str(img_path), frame)

        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
        for _ in range(5):
            writer.write(frame)
        writer.release()

        stub = _StubVehicleDetector(
            vehicles=[VehicleDetection(2, "car", 0.87, (80, 100, 180, 180))],
            ambulances=[AmbulanceDetection("ambulance", 0.90, (200, 100, 290, 180))],
        )
        logger = EmergencyEventLogger(tmp_dir / "events")
        tracker = AmbulanceConfirmationTracker(required_frames=3, confidence_threshold=0.60, cooldown_frames=10)
        proc = VideoProcessor(detector=stub, tracker=tracker, event_logger=logger)

        img_res = proc.process_image(img_path, save_output=False, show_window=False)
        assert img_res["vehicles_detected"] == 1
        assert img_res["ambulances_detected"] == 1

        tracker.reset()
        vid_res = proc.process_stream(vid_path, save_output=False, show_window=False)
        assert vid_res["frames_processed"] == 5
        assert vid_res["emergency_events_logged"] == 1
        assert len(logger.events) == 1
    print("[PASS] test_image_and_video_processing (synthetic unit test)")


def test_real_yolo_model_if_present() -> None:
    detector = VehicleDetector(model_path=VEHICLE_MODEL_PATH, allow_download=False)
    if not detector.model_loaded:
        print(f"[SKIP] test_real_yolo_model_if_present: {detector.load_message}")
        return
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = detector.detect_vehicles(frame)
    assert isinstance(dets, list)
    print(f"[PASS] test_real_yolo_model_if_present (loaded {VEHICLE_MODEL_PATH.name}, dets={len(dets)})")


def main() -> None:
    test_config()
    test_ambulance_classifier_unavailable()
    test_confidence_and_consecutive_frames()
    test_emergency_event_logging()
    test_image_and_video_processing()
    test_real_yolo_model_if_present()
    print("\nAll executable Stage 4 tests PASSED.")


if __name__ == "__main__":
    main()
