"""Automated Stage 5 test suite covering all 10 required scenarios.

Uses real SUMO TraCI simulation (`corridor_sim/`) and saves actual evidence to:
    - ../results/stage5_test_results.json
    - ../results/corridor_live_status.json
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if not os.environ.get("SUMO_HOME"):
    default_sumo = r"E:\sumo\SUMO"
    if Path(default_sumo).is_dir():
        os.environ["SUMO_HOME"] = default_sumo
        os.environ["PATH"] = f"{default_sumo}\\bin;" + os.environ.get("PATH", "")

import traci

from communication.mqtt_client import FALLBACK_STATUS, CorridorMQTTClient, make_envelope
from emergency_control.corridor_controller import CORRIDOR_SIM_DIR, CorridorController, JUNCTIONS
from emergency_control.event_validator import EmergencyEventValidator
from emergency_control.signal_safety import SafeJunctionController

RESULTS_DIR = PROJECT_ROOT / "results"
TEST_RESULTS_JSON = RESULTS_DIR / "stage5_test_results.json"


def run_sumo_corridor(cfg_name: str, with_ambulance_event: bool, simulate_comm_loss_at: int | None = None) -> dict:
    cfg_path = CORRIDOR_SIM_DIR / cfg_name
    ctrl = CorridorController()
    cmd = ["sumo", "-c", str(cfg_path)]
    traci.start(cmd)

    amb_depart_t = None
    amb_arrive_t = None
    saw_active = False
    saw_recovery = False
    saw_fallback = False
    last_snapshot = {}
    collisions = 0
    j_transitions = {}
    illegal_switches = 0

    try:
        for t in range(320):
            # Submit confirmed emergency event right as ambulance enters SUMO (t=60)
            if with_ambulance_event and t == 60:
                ev = {
                    "event_type": "AMBULANCE_DETECTED",
                    "status": "EMERGENCY_DETECTED",
                    "confidence": 0.90,
                    "consecutive_frames": 3,
                    "source": "sumo_corridor_sim",
                    "frame_index": 60,
                    "ambulance_id": "AMB_001",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                ctrl.submit_confirmed_event(ev)

            if simulate_comm_loss_at is not None and t == simulate_comm_loss_at:
                ctrl.mqtt.set_simulated_failure(True)

            snap = ctrl.step_with_traci(t)
            traci.simulationStep()
            last_snapshot = snap

            if snap["corridor_activation_status"] == "ACTIVE":
                saw_active = True
            if snap["corridor_activation_status"] == "FALLBACK_NORMAL":
                saw_fallback = True
            if any(j["mode"] == "RECOVERY" for j in snap["junctions"].values()):
                saw_recovery = True

            veh_ids = traci.vehicle.getIDList()
            if "AMB_001" in veh_ids and amb_depart_t is None:
                amb_depart_t = t
            if amb_depart_t is not None and "AMB_001" not in veh_ids and amb_arrive_t is None:
                amb_arrive_t = t

            collisions += traci.simulation.getCollidingVehiclesNumber()

        ctrl.write_live_status(last_snapshot)
        for jid in JUNCTIONS:
            jc = ctrl.junctions[jid]
            j_transitions[jid] = len(jc.transition_history)
            illegal_switches += jc.illegal_direct_switches
    finally:
        traci.close()
        mqtt_info = {
            "status": ctrl.mqtt.status,
            "is_distributed_mqtt": ctrl.mqtt.is_distributed_mqtt,
            "published": ctrl.mqtt.messages_published,
            "received": ctrl.mqtt.messages_received,
            "duplicates_dropped": ctrl.mqtt.duplicates_dropped,
            "expired_dropped": ctrl.mqtt.expired_dropped,
            "acks_count": len(ctrl.acks_received),
        }
        activated = sorted(ctrl.priority_activated_for)
        released = sorted(ctrl.priority_released_for)
        final_route = ctrl.active_route
        req_status = ctrl.emergency_request_status
        ctrl.close()

    amb_travel_s = (amb_arrive_t - amb_depart_t) if (amb_depart_t is not None and amb_arrive_t is not None) else None
    return {
        "amb_depart_t": amb_depart_t,
        "amb_arrive_t": amb_arrive_t,
        "amb_travel_s": amb_travel_s,
        "saw_active": saw_active,
        "saw_recovery": saw_recovery,
        "saw_fallback": saw_fallback,
        "collisions": collisions,
        "illegal_direct_switches": illegal_switches,
        "junction_transitions": j_transitions,
        "priority_activated_for": activated,
        "priority_released_for": released,
        "actual_route": final_route,
        "final_request_status": req_status,
        "mqtt": mqtt_info,
        "final_snapshot": last_snapshot,
    }


def test_event_validator_unit() -> dict:
    v = EmergencyEventValidator(ttl_seconds=30.0, min_confidence=0.60)
    now = datetime.now(timezone.utc)

    good = {
        "event_type": "AMBULANCE_DETECTED",
        "status": "EMERGENCY_DETECTED",
        "confidence": 0.90,
        "source": "cam1",
        "frame_index": 10,
        "timestamp_utc": now.isoformat(),
    }
    low_conf = dict(good, confidence=0.40, frame_index=11)
    unconf = dict(good, status="CANDIDATE_AMBULANCE", frame_index=12)
    expired = dict(good, frame_index=13, timestamp_utc=(now - timedelta(seconds=60)).isoformat())

    r_good = v.validate(good, now=now)
    r_dup = v.validate(good, now=now)
    r_low = v.validate(low_conf, now=now)
    r_unconf = v.validate(unconf, now=now)
    r_exp = v.validate(expired, now=now)

    passed = (
        r_good.accepted
        and not r_dup.accepted and r_dup.reason == "DUPLICATE_EVENT"
        and not r_low.accepted
        and not r_unconf.accepted
        and not r_exp.accepted
    )
    return {"passed": passed, "checks": {
        "good": r_good.reason,
        "duplicate": r_dup.reason,
        "low_conf": r_low.reason,
        "unconfirmed": r_unconf.reason,
        "expired": r_exp.reason,
    }}


def main() -> None:
    print("Running Stage 5 test suite (10 scenarios)...")

    # Scenario 1: Normal traffic without ambulance
    print("\n[Scenario 1] Normal traffic without ambulance...")
    s1 = run_sumo_corridor("corridor_normal.sumocfg", with_ambulance_event=False)

    # Scenario 2: Confirmed event validation (unit)
    print("[Scenario 2] Event validator checks...")
    s2 = test_event_validator_unit()

    # Scenarios 3-9: Full ambulance green corridor run (J1 -> J2 -> J3)
    print("[Scenarios 3-9] Full 3-junction ambulance green corridor...")
    sc = run_sumo_corridor("corridor_ambulance.sumocfg", with_ambulance_event=True)

    # Also measure ambulance WITHOUT priority (control baseline)
    print("[Control] Ambulance travel time WITHOUT priority...")
    s_no_prio = run_sumo_corridor("corridor_ambulance.sumocfg", with_ambulance_event=False)

    # Scenario 10: Communication failure & safe fallback
    print("[Scenario 10] Communication failure & safe fallback...")
    s10 = run_sumo_corridor("corridor_ambulance.sumocfg", with_ambulance_event=True, simulate_comm_loss_at=80)

    scenarios = {
        "1_normal_traffic_no_ambulance": {
            "passed": s1["collisions"] == 0 and s1["illegal_direct_switches"] == 0 and not s1["saw_active"],
            "collisions": s1["collisions"],
            "illegal_direct_switches": s1["illegal_direct_switches"],
            "junction_transitions": s1["junction_transitions"],
        },
        "2_confirmed_ambulance_detection_validation": s2,
        "3_emergency_request_received_and_acked": {
            "passed": sc["mqtt"]["acks_count"] >= 3 and sc["mqtt"]["published"] > 0,
            "acks_count": sc["mqtt"]["acks_count"],
            "comm_status": sc["mqtt"]["status"],
            "is_distributed_mqtt": sc["mqtt"]["is_distributed_mqtt"],
        },
        "4_junction_1_priority": {
            "passed": "J1" in sc["priority_activated_for"] and sc["illegal_direct_switches"] == 0,
            "activated": sc["priority_activated_for"],
        },
        "5_junction_2_coordination": {
            "passed": "J2" in sc["priority_activated_for"],
            "activated": sc["priority_activated_for"],
        },
        "6_junction_3_coordination": {
            "passed": "J3" in sc["priority_activated_for"],
            "activated": sc["priority_activated_for"],
        },
        "7_ambulance_passes_junctions": {
            "passed": sc["amb_depart_t"] is not None and sc["amb_arrive_t"] is not None,
            "depart_s": sc["amb_depart_t"],
            "arrive_s": sc["amb_arrive_t"],
            "travel_time_s": sc["amb_travel_s"],
            "actual_route": sc["actual_route"],
        },
        "8_emergency_cancellation_release": {
            "passed": set(JUNCTIONS).issubset(set(sc["priority_released_for"])),
            "released": sc["priority_released_for"],
            "final_request_status": sc["final_request_status"],
        },
        "9_return_to_normal_traffic": {
            "passed": sc["final_snapshot"]["corridor_activation_status"] == "INACTIVE" and sc["collisions"] == 0,
            "final_corridor_status": sc["final_snapshot"]["corridor_activation_status"],
            "saw_recovery": sc["saw_recovery"],
        },
        "10_comm_failure_safe_fallback": {
            "passed": s10["saw_fallback"] and s10["collisions"] == 0 and s10["illegal_direct_switches"] == 0,
            "saw_fallback": s10["saw_fallback"],
            "collisions": s10["collisions"],
            "illegal_direct_switches": s10["illegal_direct_switches"],
        },
    }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "communication_mode": sc["mqtt"]["status"],
        "is_distributed_mqtt": sc["mqtt"]["is_distributed_mqtt"],
        "ambulance_travel_time_comparison": {
            "without_priority_s": s_no_prio["amb_travel_s"],
            "with_green_corridor_s": sc["amb_travel_s"],
        },
        "scenarios": scenarios,
        "all_passed": all(v["passed"] for v in scenarios.values()),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TEST_RESULTS_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== STAGE 5 TEST RESULTS ===")
    for name, info in scenarios.items():
        tag = "PASS" if info["passed"] else "FAIL"
        print(f"  [{tag}] {name}")
    print(
        f"\nAmbulance travel time: without_priority={s_no_prio['amb_travel_s']}s | "
        f"with_green_corridor={sc['amb_travel_s']}s"
    )
    print(f"Communication mode   : {sc['mqtt']['status']} (distributed={sc['mqtt']['is_distributed_mqtt']})")
    print(f"Saved evidence to    : {TEST_RESULTS_JSON}")


if __name__ == "__main__":
    main()
