"""Interactive or headless demo runner for the 3-intersection Green Corridor.

Usage:
    python emergency_control/run_corridor_demo.py
    python emergency_control/run_corridor_demo.py --gui
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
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

from emergency_control.corridor_controller import CORRIDOR_SIM_DIR, CorridorController


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-intersection Green Corridor SUMO demo")
    parser.add_argument("--gui", action="store_true", help="Launch SUMO-GUI visualization")
    parser.add_argument("--steps", type=int, default=300, help="Simulation steps (seconds)")
    args = parser.parse_args()

    sumo_bin = "sumo-gui" if args.gui else "sumo"
    cfg_path = CORRIDOR_SIM_DIR / "corridor_ambulance.sumocfg"
    ctrl = CorridorController()
    print(f"Communication status: {ctrl.mqtt.status} (distributed={ctrl.mqtt.is_distributed_mqtt})")

    traci.start([sumo_bin, "-c", str(cfg_path)])
    try:
        for t in range(args.steps):
            if t == 60:
                ctrl.submit_confirmed_event({
                    "event_type": "AMBULANCE_DETECTED",
                    "status": "EMERGENCY_DETECTED",
                    "confidence": 0.90,
                    "consecutive_frames": 3,
                    "source": "sumo_corridor_demo",
                    "frame_index": 60,
                    "ambulance_id": "AMB_001",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                })
                print(f"[t={t:3d}s] Confirmed emergency event published for AMB_001")

            snap = ctrl.step_with_traci(t)
            traci.simulationStep()
            if t % 15 == 0 or t == 60:
                ctrl.write_live_status(snap)
                jstates = " | ".join(
                    f"{j}:{d['phase_name']}({d['mode']})" for j, d in snap["junctions"].items()
                )
                print(f"[t={t:3d}s] corridor={snap['corridor_activation_status']:8s} | {jstates}")
    finally:
        traci.close()
        ctrl.close()


if __name__ == "__main__":
    main()
