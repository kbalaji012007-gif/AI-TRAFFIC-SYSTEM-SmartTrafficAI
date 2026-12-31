"""Fixed-time traffic signal baseline runner using the exact Stage 2 simulation.

Evaluates the unmodified Stage 2 4-stage fixed-time controller
(`simulation/network.net.xml` + `simulation/routes.rou.xml`) and records the
same metrics used to evaluate the trained RL agent.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

# Ensure SUMO_HOME is available even in a fresh terminal session
if not os.environ.get("SUMO_HOME"):
    default_sumo = r"E:\sumo\SUMO"
    if Path(default_sumo).is_dir():
        os.environ["SUMO_HOME"] = default_sumo
        os.environ["PATH"] = f"{default_sumo}\\bin;" + os.environ.get("PATH", "")

import traci

from environment import INCOMING_EDGES, NET_FILE, ROUTE_FILE


def run_fixed_time_evaluation(
    num_seconds: int = 1000,
    sumo_seed: int = 42,
    use_gui: bool = False,
) -> dict[str, float | int | str]:
    """Run Stage 2's fixed-time controller and return actual simulation metrics."""
    sumo_bin = "sumo-gui" if use_gui else "sumo"

    with tempfile.TemporaryDirectory() as tmpdir:
        tripinfo_path = Path(tmpdir) / "fixed_tripinfo.xml"
        cmd = [
            sumo_bin,
            "-n", str(NET_FILE),
            "-r", str(ROUTE_FILE),
            "--begin", "0",
            "--end", str(num_seconds),
            "--seed", str(sumo_seed),
            "--time-to-teleport", "-1",
            "--no-warnings", "true",
            "--no-step-log", "true",
            "--tripinfo-output", str(tripinfo_path),
        ]

        traci.start(cmd)
        queue_samples: list[int] = []
        step = 0
        try:
            while step < num_seconds:
                traci.simulationStep()
                halted = sum(
                    traci.edge.getLastStepHaltingNumber(edge) for edge in INCOMING_EDGES
                )
                queue_samples.append(halted)
                step += 1
        finally:
            traci.close()

        trips = ET.parse(tripinfo_path).getroot().findall("tripinfo")
        completed = len(trips)
        avg_wait = (
            sum(float(t.get("waitingTime", "0")) for t in trips) / completed
            if completed > 0
            else 0.0
        )
        avg_travel = (
            sum(float(t.get("duration", "0")) for t in trips) / completed
            if completed > 0
            else 0.0
        )
        avg_time_loss = (
            sum(float(t.get("timeLoss", "0")) for t in trips) / completed
            if completed > 0
            else 0.0
        )
        avg_queue = sum(queue_samples) / len(queue_samples) if queue_samples else 0.0

    return {
        "controller": "Fixed-Time (Stage 2 Baseline)",
        "simulation_seconds": num_seconds,
        "completed_vehicles": completed,
        "avg_waiting_time_s": round(avg_wait, 2),
        "avg_queue_length_veh": round(avg_queue, 2),
        "avg_travel_time_s": round(avg_travel, 2),
        "avg_time_loss_s": round(avg_time_loss, 2),
    }


if __name__ == "__main__":
    results = run_fixed_time_evaluation(num_seconds=1000, sumo_seed=42, use_gui=False)
    print("\n--- Fixed-Time Baseline Evaluation ---")
    for k, v in results.items():
        print(f"  {k}: {v}")
