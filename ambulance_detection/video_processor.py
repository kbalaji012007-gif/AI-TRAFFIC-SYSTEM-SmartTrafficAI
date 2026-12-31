"""OpenCV processor for images, recorded videos, and live webcam feeds.

Pipeline (prepared for future controller integration — does NOT override SUMO/RL):
    Camera/Image/Video -> YOLO VehicleDetector -> AmbulanceConfirmationTracker
    -> EmergencyEventLogger (timestamped JSON in detection_results/)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ambulance_classifier import AmbulanceConfirmationTracker
from config import (
    CONFIRM_CONSECUTIVE_FRAMES,
    RESULTS_DIR,
    VEHICLE_CONFIDENCE_THRESHOLD,
    VEHICLE_MODEL_PATH,
)
from detector import VehicleDetector
from emergency_event import EmergencyEvent, EmergencyEventLogger


class VideoProcessor:
    """Processes images, recorded videos, or webcam frames through YOLO + OpenCV."""

    def __init__(
        self,
        detector: VehicleDetector,
        tracker: AmbulanceConfirmationTracker | None = None,
        event_logger: EmergencyEventLogger | None = None,
        direction: str | None = None,
        ambulance_id: str | None = None,
    ) -> None:
        self.detector = detector
        self.tracker = tracker or AmbulanceConfirmationTracker(
            required_frames=CONFIRM_CONSECUTIVE_FRAMES
        )
        self.event_logger = event_logger or EmergencyEventLogger(RESULTS_DIR)
        # Only populated when genuinely known from camera metadata / caller
        self.direction = direction
        self.ambulance_id = ambulance_id

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        source: str,
        frame_index: int = 0,
    ) -> tuple[np.ndarray, list, list, object]:
        """Run detection, confirmation, event logging, and annotation on one frame."""
        vehicles = self.detector.detect_vehicles(frame_bgr)
        ambulances = self.detector.detect_ambulances(frame_bgr)
        status = self.tracker.update(ambulances)

        if status.trigger_event and status.best_detection is not None:
            event = EmergencyEvent(
                confidence=round(status.best_detection.confidence, 4),
                consecutive_frames=status.consecutive_hits,
                source=source,
                frame_index=frame_index,
                bbox_xyxy=list(status.best_detection.bbox_xyxy),
                ambulance_id=self.ambulance_id,
                direction=self.direction,
            )
            self.event_logger.log_event(event)

        if status.detection_status == "AMBULANCE_CONFIRMED":
            banner = f"AMBULANCE DETECTED ({status.consecutive_hits} frames) | {status.emergency_decision}"
        elif status.detection_status == "CANDIDATE_AMBULANCE":
            banner = f"CANDIDATE AMBULANCE ({status.consecutive_hits}/{self.tracker.required_frames})"
        else:
            amb_note = "" if self.detector.ambulance_classifier.available else " | amb-model: NOT TRAINED"
            banner = f"Vehicles: {len(vehicles)} | Monitoring{amb_note}"

        annotated = self.detector.draw_annotations(frame_bgr, vehicles, ambulances, banner)
        return annotated, vehicles, ambulances, status

    def process_image(
        self,
        image_path: str | Path,
        save_output: bool = True,
        show_window: bool = False,
    ) -> dict[str, int | str]:
        """Process a single image file."""
        path = Path(image_path)
        frame = cv2.imread(str(path))
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {path}")

        annotated, vehicles, ambulances, status = self.process_frame(
            frame, source=str(path.name), frame_index=0
        )

        output_path = ""
        if save_output:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            out_file = RESULTS_DIR / f"annotated_{path.name}"
            cv2.imwrite(str(out_file), annotated)
            output_path = str(out_file)

        if show_window:
            cv2.imshow("SmartTrafficAI - Detection", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return {
            "source": str(path),
            "vehicles_detected": len(vehicles),
            "ambulances_detected": len(ambulances),
            "detection_status": status.detection_status,
            "output_image": output_path,
        }

    def process_stream(
        self,
        source: str | int,
        save_output: bool = False,
        show_window: bool = True,
        max_frames: int | None = None,
        on_event: Callable[[EmergencyEvent], None] | None = None,
    ) -> dict[str, int | str]:
        """Process a recorded video file or live webcam index frame by frame.

        Press 'q' or 'Esc' in the OpenCV window (or Ctrl+C in terminal) to stop safely.
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")

        writer = None
        output_path = ""
        if save_output:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            stem = f"webcam_{source}" if isinstance(source, int) else Path(source).stem
            out_file = RESULTS_DIR / f"annotated_{stem}.mp4"
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_file), fourcc, fps, (width, height))
            if not writer.isOpened():
                cap.release()
                raise RuntimeError(
                    f"Failed to open VideoWriter for MP4 output: {out_file} "
                    f"(codec=mp4v, fps={fps}, size={width}x{height})"
                )
            output_path = str(out_file)

        source_label = f"webcam:{source}" if isinstance(source, int) else Path(source).name
        frames_processed = 0
        total_vehicles = 0
        events_before = len(self.event_logger.events)

        try:
            while True:
                if max_frames is not None and frames_processed >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break

                annotated, vehicles, _, status = self.process_frame(
                    frame, source=source_label, frame_index=frames_processed
                )
                total_vehicles += len(vehicles)
                frames_processed += 1

                if status.trigger_event and on_event is not None and self.event_logger.events:
                    on_event(self.event_logger.events[-1])

                if writer is not None:
                    writer.write(annotated)

                if show_window:
                    cv2.imshow("SmartTrafficAI - Ambulance & Vehicle Detection", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):  # 'q' or Esc
                        print("Stopped safely by user.")
                        break
        except KeyboardInterrupt:
            print("Stopped safely via KeyboardInterrupt.")
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if show_window:
                cv2.destroyAllWindows()

        return {
            "source": source_label,
            "frames_processed": frames_processed,
            "total_vehicle_detections": total_vehicles,
            "emergency_events_logged": len(self.event_logger.events) - events_before,
            "output_video": output_path,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SmartTrafficAI Stage 4 YOLO + OpenCV Processor")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path to an input image file")
    group.add_argument("--video", type=str, help="Path to a recorded video file")
    group.add_argument("--webcam", action="store_true", help="Use live webcam input")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--model", type=str, default=str(VEHICLE_MODEL_PATH), help="Path to YOLO vehicle model")
    parser.add_argument("--conf", type=float, default=VEHICLE_CONFIDENCE_THRESHOLD, help="Vehicle confidence threshold")
    parser.add_argument("--direction", type=str, default=None, help="Optional known camera approach direction")
    parser.add_argument("--allow-download", action="store_true", help="Allow Ultralytics to download yolo11n.pt if missing")
    parser.add_argument("--save", action="store_true", help="Save annotated output to detection_results/")
    parser.add_argument("--no-display", action="store_true", help="Run headless without opening an OpenCV window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = VehicleDetector(
        model_path=args.model,
        confidence_threshold=args.conf,
        allow_download=args.allow_download,
    )
    if not detector.model_loaded:
        print(detector.load_message)
        print("Re-run with --allow-download or place yolo11n.pt inside ambulance_detection/models/.")
        return

    if not detector.ambulance_classifier.available:
        print(f"[INFO] {detector.ambulance_classifier.unavailable_reason}")

    processor = VideoProcessor(detector=detector, direction=args.direction)

    if args.image:
        summary = processor.process_image(
            args.image, save_output=args.save, show_window=not args.no_display
        )
    elif args.video:
        summary = processor.process_stream(
            args.video, save_output=args.save, show_window=not args.no_display
        )
    else:
        summary = processor.process_stream(
            args.camera_index, save_output=args.save, show_window=not args.no_display
        )

    print("Processing summary:", summary)


if __name__ == "__main__":
    main()
