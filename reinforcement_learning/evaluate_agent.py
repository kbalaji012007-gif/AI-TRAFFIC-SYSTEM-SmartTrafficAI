"""Evaluate and compare Fixed-Time Baseline vs. Trained DQN RL Controller.

Uses identical network demand (`simulation/routes.rou.xml`) and simulation
duration (`1000 s`) for a fair comparison.

Outputs:
    - ../results/rl_vs_fixed_comparison.csv
    - ../results/rl_vs_fixed_comparison.png
"""

from __future__ import annotations

import csv
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import DQN

from environment import INCOMING_EDGES, MODELS_DIR, RESULTS_DIR, make_env
from fixed_time_controller import run_fixed_time_evaluation

MODEL_PATH = MODELS_DIR / "dqn_traffic_model.zip"
COMPARISON_CSV = RESULTS_DIR / "rl_vs_fixed_comparison.csv"
COMPARISON_PLOT = RESULTS_DIR / "rl_vs_fixed_comparison.png"


def run_rl_evaluation(
    model_path: Path = MODEL_PATH,
    num_seconds: int = 1000,
    sumo_seed: int = 42,
) -> dict[str, float | int | str]:
    """Load trained DQN model and evaluate deterministically on SUMO-RL."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run train_agent.py first."
        )

    model = DQN.load(str(model_path), device="cpu")

    tripinfo_path = Path.cwd() / "_rl_eval_tripinfo.xml"
    tripinfo_path.unlink(missing_ok=True)
    env = make_env(
        use_gui=False,
        num_seconds=num_seconds,
        delta_time=5,
        yellow_time=3,
        min_green=10,
        max_green=50,
        sumo_seed=sumo_seed,
        fixed_ts=False,
        tripinfo_output=str(tripinfo_path),
    )

    obs, _ = env.reset()
    queue_samples: list[int] = []
    total_reward = 0.0
    terminated = False
    truncated = False
    ts = env.traffic_signals[env.ts_ids[0]]

    try:
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            total_reward += float(reward)
            halted = sum(
                ts.sumo.edge.getLastStepHaltingNumber(edge) for edge in INCOMING_EDGES
            )
            queue_samples.append(halted)
    finally:
        env.close()

    trips = ET.parse(tripinfo_path).getroot().findall("tripinfo")
    tripinfo_path.unlink(missing_ok=True)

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
        "controller": "RL Agent (DQN, 2-Phase)",
        "simulation_seconds": num_seconds,
        "completed_vehicles": completed,
        "avg_waiting_time_s": round(avg_wait, 2),
        "avg_queue_length_veh": round(avg_queue, 2),
        "avg_travel_time_s": round(avg_travel, 2),
        "avg_time_loss_s": round(avg_time_loss, 2),
        "total_eval_reward": round(total_reward, 2),
    }


def save_comparison_csv(rows: list[dict[str, float | int | str]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "controller",
        "simulation_seconds",
        "completed_vehicles",
        "avg_waiting_time_s",
        "avg_queue_length_veh",
        "avg_travel_time_s",
        "avg_time_loss_s",
    ]
    with COMPARISON_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_comparison_plot(rows: list[dict[str, float | int | str]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    labels = ["Fixed-Time\n(Stage 2)", "RL Agent\n(DQN 2-Phase)"]
    colors = ["#4C72B0", "#55A868"]

    metrics = [
        ("avg_waiting_time_s", "Avg Waiting Time (s)", "Lower is better"),
        ("avg_queue_length_veh", "Avg Queue Length (veh)", "Lower is better"),
        ("completed_vehicles", "Completed Vehicles", "Higher is better"),
        ("avg_travel_time_s", "Avg Travel Time (s)", "Lower is better"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    fig.suptitle("Fixed-Time vs. DQN RL Traffic Signal Controller", fontsize=13, fontweight="bold")

    for ax, (key, title, note) in zip(axes.flat, metrics):
        values = [float(r[key]) for r in rows]
        bars = ax.bar(labels, values, color=colors, width=0.55)
        ax.set_title(f"{title}\n({note})", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.2f}" if key != "completed_vehicles" else f"{int(val)}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_ylim(0, max(values) * 1.22 if max(values) > 0 else 1)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(COMPARISON_PLOT, dpi=150)
    plt.close(fig)


def main() -> None:
    print("1/2 Running Fixed-Time baseline evaluation...")
    fixed_res = run_fixed_time_evaluation(num_seconds=1000, sumo_seed=42)

    print("2/2 Running trained DQN RL agent evaluation...")
    rl_res = run_rl_evaluation(model_path=MODEL_PATH, num_seconds=1000, sumo_seed=42)

    rows = [fixed_res, rl_res]
    save_comparison_csv(rows)
    save_comparison_plot(rows)

    print("\n=== Comparison Results (Actual Simulation Output) ===")
    for r in rows:
        print(
            f"  {r['controller']:32s} | "
            f"completed={r['completed_vehicles']:3d} | "
            f"wait={r['avg_waiting_time_s']:6.2f}s | "
            f"queue={r['avg_queue_length_veh']:5.2f} veh | "
            f"travel={r['avg_travel_time_s']:6.2f}s"
        )
    print(f"\nSaved CSV  : {COMPARISON_CSV}")
    print(f"Saved plot : {COMPARISON_PLOT}")


if __name__ == "__main__":
    main()
