"""Run the baseline fixed-time SUMO simulation and export real metrics to CSV.

Outputs:
    - simulation/tripinfo.xml
    - simulation/summary.xml
    - simulation/detector_output.xml
    - results/baseline_traffic_results.csv
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SIM_DIR.parent / "results"
SUMOCFG = SIM_DIR / "simulation.sumocfg"
TRIPINFO_FILE = SIM_DIR / "tripinfo.xml"
SUMMARY_FILE = SIM_DIR / "summary.xml"
CSV_FILE = RESULTS_DIR / "baseline_traffic_results.csv"


def find_sumo() -> str:
    exe = shutil.which("sumo")
    if exe:
        return exe
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        candidate = Path(sumo_home) / "bin" / "sumo.exe"
        if candidate.is_file():
            return str(candidate)
        candidate = Path(sumo_home) / "bin" / "sumo"
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        "Could not find 'sumo'. Ensure SUMO is installed and SUMO_HOME/bin is on PATH."
    )


def parse_metrics() -> dict[str, str | int | float]:
    # Summary XML -> inserted, ended, final simulation time, collisions
    summary_root = ET.parse(SUMMARY_FILE).getroot()
    steps = summary_root.findall("step")
    if not steps:
        raise RuntimeError("summary.xml contains no simulation steps.")
    last = steps[-1]
    sim_duration = float(last.get("time", "0"))
    total_inserted = int(last.get("inserted", "0"))
    total_arrived = int(last.get("ended", "0"))
    total_running = int(last.get("running", "0"))
    total_waiting = int(last.get("waiting", "0"))
    total_collisions = int(last.get("collisions", "0"))

    # Tripinfo XML -> waiting time, duration, time loss for completed trips
    trip_root = ET.parse(TRIPINFO_FILE).getroot()
    trips = trip_root.findall("tripinfo")
    completed = len(trips)

    if completed > 0:
        avg_wait = sum(float(t.get("waitingTime", "0")) for t in trips) / completed
        avg_time_loss = sum(float(t.get("timeLoss", "0")) for t in trips) / completed
        avg_duration = sum(float(t.get("duration", "0")) for t in trips) / completed
    else:
        avg_wait = 0.0
        avg_time_loss = 0.0
        avg_duration = 0.0

    # Per-vehicle-type counts among completed trips
    vtype_counts = {"car": 0, "bus": 0, "motorcycle": 0}
    for t in trips:
        vt = t.get("vType", "")
        if vt in vtype_counts:
            vtype_counts[vt] += 1

    return {
        "scenario": "baseline_fixed_time",
        "simulation_duration_s": round(sim_duration, 2),
        "total_vehicles_inserted": total_inserted,
        "total_vehicles_completed": completed,
        "vehicles_still_running_at_end": total_running,
        "vehicles_waiting_to_insert": total_waiting,
        "completed_cars": vtype_counts["car"],
        "completed_buses": vtype_counts["bus"],
        "completed_motorcycles": vtype_counts["motorcycle"],
        "avg_waiting_time_s": round(avg_wait, 2),
        "avg_time_loss_s": round(avg_time_loss, 2),
        "avg_trip_duration_s": round(avg_duration, 2),
        "total_collisions": total_collisions,
        "summary_ended_check": total_arrived,
    }


def main() -> None:
    sumo = find_sumo()
    print(f"Running SUMO baseline simulation using: {sumo}")

    result = subprocess.run(
        [sumo, "-c", str(SUMOCFG)],
        cwd=str(SIM_DIR),
        capture_output=True,
        text=True,
    )
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr, file=sys.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"SUMO failed with exit code {result.returncode}")

    metrics = parse_metrics()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in metrics.items():
            if k == "summary_ended_check":
                continue
            writer.writerow([k, v])

    print("\n--- Baseline Simulation Metrics ---")
    for k, v in metrics.items():
        if k == "summary_ended_check":
            continue
        print(f"  {k}: {v}")
    print(f"\nSaved metrics to: {CSV_FILE}")


if __name__ == "__main__":
    main()
