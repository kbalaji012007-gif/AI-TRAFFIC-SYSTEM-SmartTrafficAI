"""Coordinated 3-intersection emergency green corridor controller (J1 -> J2 -> J3).

Uses real SUMO TraCI vehicle route/position telemetry and MQTT (or explicitly
labelled IN_MEMORY_FALLBACK_NO_BROKER). Writes real live status snapshots to
`../results/corridor_live_status.json` for the FastAPI/WebSocket dashboard.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure SUMO_HOME is available
if not os.environ.get("SUMO_HOME"):
    default_sumo = r"E:\sumo\SUMO"
    if Path(default_sumo).is_dir():
        os.environ["SUMO_HOME"] = default_sumo
        os.environ["PATH"] = f"{default_sumo}\\bin;" + os.environ.get("PATH", "")

import traci

from communication.mqtt_client import (
    TOPIC_EMERGENCY_EVENTS,
    CorridorMQTTClient,
    make_envelope,
    topic_ack,
    topic_priority,
    topic_status,
)
from emergency_control.event_validator import EmergencyEventValidator
from emergency_control.signal_safety import SafeJunctionController

JUNCTIONS = ("J1", "J2", "J3")
# Maps each junction to the incoming edge along the W->E arterial
JUNCTION_EW_INCOMING = {
    "J1": ("W_J1", "J2_J1"),
    "J2": ("J1_J2", "J3_J2"),
    "J3": ("J2_J3", "E_J3"),
}
RESULTS_DIR = PROJECT_ROOT / "results"
LIVE_STATUS_FILE = RESULTS_DIR / "corridor_live_status.json"
CORRIDOR_SIM_DIR = Path(__file__).resolve().parent / "corridor_sim"


def upcoming_junctions_from_route(route_edges: list[str], current_edge: str) -> list[str]:
    """Determine upcoming corridor junctions from the ACTUAL TraCI vehicle route."""
    if not route_edges:
        return []
    # Find position in route (ignoring internal ':' edges by keeping last known edge)
    clean_edge = current_edge if not current_edge.startswith(":") else ""
    start_idx = 0
    if clean_edge and clean_edge in route_edges:
        start_idx = route_edges.index(clean_edge)

    remaining = route_edges[start_idx:]
    upcoming: list[str] = []
    for edge in remaining:
        for jid, in_edges in JUNCTION_EW_INCOMING.items():
            if edge in in_edges and jid not in upcoming:
                upcoming.append(jid)
    return upcoming


class CorridorController:
    """Coordinates J1, J2, J3 safely with MQTT pub/sub and fallback protection."""

    def __init__(
        self,
        mqtt_client: CorridorMQTTClient | None = None,
        status_file: Path = LIVE_STATUS_FILE,
    ) -> None:
        self.mqtt = mqtt_client or CorridorMQTTClient(client_id="corridor_controller")
        self.mqtt.connect()

        self.validator = EmergencyEventValidator(ttl_seconds=30.0, min_confidence=0.60)
        self.junctions: dict[str, SafeJunctionController] = {
            jid: SafeJunctionController(
                junction_id=jid,
                normal_green=25,
                min_green=10,
                yellow_time=3,
                all_red_time=2,
                initial_phase="NS_GREEN" if idx % 2 == 1 else "EW_GREEN",
            )
            for idx, jid in enumerate(JUNCTIONS)
        }
        self.status_file = status_file
        self.active_event: dict[str, Any] | None = None
        self.active_ambulance_id: str | None = None
        self.active_route: list[str] | None = None
        self.acks_received: list[dict[str, Any]] = []
        self.priority_activated_for: set[str] = set()
        self.priority_released_for: set[str] = set()
        self.corridor_status: str = "INACTIVE"
        self.emergency_request_status: str = "NONE"

        # Wire junction subscriptions and ACK handlers
        self.mqtt.subscribe(TOPIC_EMERGENCY_EVENTS, self._on_emergency_event)
        for jid in JUNCTIONS:
            self.mqtt.subscribe(topic_priority(jid), lambda t, env, j=jid: self._on_priority_cmd(j, env))
            self.mqtt.subscribe(topic_ack(jid), self._on_ack)

    def _on_emergency_event(self, topic: str, envelope: dict[str, Any]) -> None:
        payload = envelope.get("payload", {})
        val = self.validator.validate(payload)
        if not val.accepted:
            self.emergency_request_status = f"REJECTED:{val.reason}"
            return
        self.active_event = val.event
        self.emergency_request_status = "RECEIVED_CONFIRMED"
        amb_id = payload.get("ambulance_id")
        if amb_id:
            self.active_ambulance_id = str(amb_id)

    def _on_priority_cmd(self, jid: str, envelope: dict[str, Any]) -> None:
        payload = envelope.get("payload", {})
        action = payload.get("action")
        jctrl = self.junctions[jid]
        accepted = False
        if action == "PREEMPT":
            jctrl.request_priority(payload.get("requested_phase", "EW_GREEN"))
            self.priority_activated_for.add(jid)
            accepted = True
        elif action == "RELEASE":
            jctrl.release_priority()
            self.priority_released_for.add(jid)
            accepted = True

        ack = make_envelope(
            {
                "junction_id": jid,
                "in_reply_to": envelope.get("message_id"),
                "action": action,
                "accepted": accepted,
                "current_phase": jctrl.phase_name,
                "safety_state": jctrl.mode,
            },
            source=jid,
        )
        self.mqtt.publish(topic_ack(jid), ack)

    def _on_ack(self, topic: str, envelope: dict[str, Any]) -> None:
        self.acks_received.append(envelope.get("payload", {}))

    def submit_confirmed_event(self, event: dict[str, Any]) -> bool:
        """Publish a Stage 4 EmergencyEvent into the MQTT/fallback channel."""
        env = make_envelope(event, source="ambulance_detection", ttl_seconds=30.0)
        return self.mqtt.publish(TOPIC_EMERGENCY_EVENTS, env)

    def step_with_traci(self, sim_time: int) -> dict[str, Any]:
        """Coordinate J1, J2, J3 for 1 simulation second using real TraCI state."""
        # Safe fallback if communication link is lost
        if self.mqtt.simulated_failure or not self.mqtt.connected:
            for jid, jctrl in self.junctions.items():
                if jctrl.priority_phase is not None:
                    jctrl.release_priority()
                st = jctrl.step(sim_time)
                traci.trafficlight.setRedYellowGreenState(jid, st)
            self.corridor_status = "FALLBACK_NORMAL"
            return self.get_status_snapshot(sim_time)

        # Read actual ambulance telemetry from SUMO if an ambulance ID is active
        if self.active_ambulance_id and self.active_ambulance_id in traci.vehicle.getIDList():
            route = list(traci.vehicle.getRoute(self.active_ambulance_id))
            curr_edge = traci.vehicle.getRoadID(self.active_ambulance_id)
            self.active_route = route
            upcoming = upcoming_junctions_from_route(route, curr_edge)

            # Activate next upcoming junctions (look-ahead up to 2 junctions along route)
            target_set = set(upcoming[:2])
            for jid in JUNCTIONS:
                jctrl = self.junctions[jid]
                if jid in target_set and jctrl.priority_phase is None:
                    cmd = make_envelope(
                        {
                            "junction_id": jid,
                            "requested_phase": "EW_GREEN",
                            "ambulance_id": self.active_ambulance_id,
                            "route_edges": route,
                            "action": "PREEMPT",
                        },
                        source="corridor_controller",
                    )
                    self.mqtt.publish(topic_priority(jid), cmd)
                elif jid not in target_set and jctrl.priority_phase is not None:
                    rel = make_envelope(
                        {
                            "junction_id": jid,
                            "ambulance_id": self.active_ambulance_id,
                            "action": "RELEASE",
                        },
                        source="corridor_controller",
                    )
                    self.mqtt.publish(topic_priority(jid), rel)

            self.corridor_status = "ACTIVE" if target_set else "INACTIVE"
        elif self.active_ambulance_id and self.active_route is not None:
            # Ambulance has finished its route -> release any remaining priority
            for jid, jctrl in self.junctions.items():
                if jctrl.priority_phase is not None:
                    rel = make_envelope(
                        {"junction_id": jid, "ambulance_id": self.active_ambulance_id, "action": "RELEASE"},
                        source="corridor_controller",
                    )
                    self.mqtt.publish(topic_priority(jid), rel)
            self.corridor_status = "INACTIVE"
            self.emergency_request_status = "COMPLETED_AND_RELEASED"
        else:
            self.corridor_status = "INACTIVE"

        # Step every junction safely and apply TLS state to SUMO
        for jid, jctrl in self.junctions.items():
            st = jctrl.step(sim_time)
            traci.trafficlight.setRedYellowGreenState(jid, st)
            hb = make_envelope(jctrl.snapshot(), source=jid)
            self.mqtt.publish(topic_status(jid), hb)

        return self.get_status_snapshot(sim_time)

    def get_status_snapshot(self, sim_time: int) -> dict[str, Any]:
        return {
            "simulation_time_s": sim_time,
            "ambulance_detection_status": (
                self.active_event.get("event_type", "NONE") if self.active_event else "NO_AMBULANCE_DETECTED"
            ),
            "emergency_request_status": self.emergency_request_status,
            "emergency_event_timestamp": (
                self.active_event.get("timestamp_utc") if self.active_event else None
            ),
            "ambulance_confidence": (
                self.active_event.get("confidence") if self.active_event else None
            ),
            "ambulance_route": self.active_route,
            "corridor_activation_status": self.corridor_status,
            "communication_status": self.mqtt.status,
            "is_distributed_mqtt": self.mqtt.is_distributed_mqtt,
            "junctions": {jid: jctrl.snapshot() for jid, jctrl in self.junctions.items()},
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    def write_live_status(self, snapshot: dict[str, Any]) -> None:
        self.status_file.parent.mkdir(parents=True, exist_ok=True)
        self.status_file.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    def close(self) -> None:
        self.mqtt.disconnect()
