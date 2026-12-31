"""Validates incoming Stage 4 EmergencyEvent records before preemption."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass
class ValidationResult:
    accepted: bool
    reason: str
    event_key: str | None = None
    event: dict[str, Any] | None = None


class EmergencyEventValidator:
    """Accepts only confirmed, fresh, non-duplicate AMBULANCE_DETECTED events.

    Never fabricates missing `ambulance_id`, `direction`, or `route`.
    """

    def __init__(self, ttl_seconds: float = 30.0, min_confidence: float = 0.60) -> None:
        self.ttl_seconds = float(ttl_seconds)
        self.min_confidence = float(min_confidence)
        self._seen_keys: set[str] = set()

    def reset(self) -> None:
        self._seen_keys.clear()

    def validate(
        self,
        event: dict[str, Any],
        now: datetime | None = None,
    ) -> ValidationResult:
        if not isinstance(event, dict):
            return ValidationResult(False, "INVALID_EVENT_FORMAT")

        if event.get("event_type") != "AMBULANCE_DETECTED":
            return ValidationResult(False, f"UNSUPPORTED_EVENT_TYPE:{event.get('event_type')}")

        if event.get("status") != "EMERGENCY_DETECTED":
            return ValidationResult(False, f"UNCONFIRMED_STATUS:{event.get('status')}")

        try:
            confidence = float(event.get("confidence", 0.0))
        except (TypeError, ValueError):
            return ValidationResult(False, "INVALID_CONFIDENCE")

        if confidence < self.min_confidence:
            return ValidationResult(False, f"CONFIDENCE_BELOW_THRESHOLD:{confidence:.3f}")

        ts_raw = event.get("timestamp_utc")
        if not ts_raw:
            return ValidationResult(False, "MISSING_TIMESTAMP")

        ref_now = now or datetime.now(timezone.utc)
        try:
            ev_time = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
        except ValueError:
            return ValidationResult(False, "INVALID_TIMESTAMP")

        age_s = (ref_now - ev_time).total_seconds()
        if age_s > self.ttl_seconds:
            return ValidationResult(False, f"EVENT_EXPIRED:{age_s:.1f}s")

        # Duplicate detection key (uses real fields only — never invented)
        key = "|".join([
            str(event.get("source", "")),
            str(event.get("frame_index", "")),
            str(event.get("timestamp_utc", "")),
            str(event.get("ambulance_id", "")),
        ])
        if key in self._seen_keys:
            return ValidationResult(False, "DUPLICATE_EVENT", event_key=key)

        self._seen_keys.add(key)
        return ValidationResult(True, "ACCEPTED", event_key=key, event=dict(event))
