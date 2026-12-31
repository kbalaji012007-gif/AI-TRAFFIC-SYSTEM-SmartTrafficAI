"""Structured emergency event schema and timestamped JSON persistence.

Note: Only includes `ambulance_id` or `direction` when actually determined.
Never fabricates vehicle identity, GPS coordinates, or approach direction.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import RESULTS_DIR


@dataclass
class EmergencyEvent:
    """Structured event generated for future traffic-controller integration."""

    event_type: str = "AMBULANCE_DETECTED"
    status: str = "EMERGENCY_DETECTED"
    confidence: float = 0.0
    consecutive_frames: int = 0
    source: str = "unknown"
    frame_index: int | None = None
    bbox_xyxy: list[int] | None = None
    ambulance_id: str | None = None
    direction: str | None = None
    controller_action: str = "PENDING_FUTURE_INTEGRATION"
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        """Return clean JSON-serializable dict, omitting unknown optional fields."""
        data = asdict(self)
        return {k: v for k, v in data.items() if v is not None}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


class EmergencyEventLogger:
    """Saves structured emergency detection events as timestamped JSON files."""

    def __init__(self, output_dir: Path = RESULTS_DIR) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.events: list[EmergencyEvent] = []

    def log_event(self, event: EmergencyEvent) -> Path:
        """Persist an emergency event to disk and append it to the in-memory list."""
        self.events.append(event)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        file_path = self.output_dir / f"emergency_event_{ts}.json"
        file_path.write_text(event.to_json(), encoding="utf-8")
        return file_path
