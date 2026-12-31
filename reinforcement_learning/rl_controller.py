"""Live SUMO-GUI demonstration of the trained DQN RL traffic signal controller.

Usage:
    python rl_controller.py

Prints the selected traffic phase, incoming vehicle counts (N, S, E, W),
queue length, total waiting time, and reward on every RL decision step.
"""

from __future__ import annotations

from pathlib import Path

from stable_baselines3 import DQN

from environment import INCOMING_EDGES, MODELS_DIR, make_env

PHASE_NAMES = {
    0: "NS Green (GGgrrrGGgrrr)",
    1: "EW Green (rrrGGgrrrGGg)",
}

MODEL_PATH = MODELS_DIR / "dqn_traffic_model.zip"


def run_gui_demo(model_path: Path = MODEL_PATH, num_seconds: int = 1000) -> None:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run train_agent.py first."
        )

    print(f"Loading trained DQN model from: {model_path}")
    model = DQN.load(str(model_path), device="cpu")

    env = make_env(
        use_gui=True,
        num_seconds=num_seconds,
        delta_time=5,
        yellow_time=3,
        min_green=10,
        max_green=50,
        sumo_seed=42,
        fixed_ts=False,
    )

    obs, _ = env.reset()
    ts = env.traffic_signals[env.ts_ids[0]]

    print("\nSUMO-GUI launched. Click Play (or press Space) in SUMO-GUI to watch the AI controller.")
    print("-" * 88)
    print(f"{'t(s)':>5s} | {'Selected Phase':24s} | {'Veh (N/S/E/W)':>15s} | {'Queue':>5s} | {'Wait(s)':>7s} | {'Reward':>7s}")
    print("-" * 88)

    terminated = False
    truncated = False
    try:
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            action_idx = int(action)
            obs, reward, terminated, truncated, info = env.step(action_idx)

            counts = [ts.sumo.edge.getLastStepVehicleNumber(e) for e in INCOMING_EDGES]
            queue = sum(ts.sumo.edge.getLastStepHaltingNumber(e) for e in INCOMING_EDGES)
            wait_sum = float(info.get("system_total_waiting_time", 0.0))
            sim_t = int(env.sim_step)

            print(
                f"{sim_t:5d} | {PHASE_NAMES.get(action_idx, str(action_idx)):24s} | "
                f"{counts[0]:>3d}/{counts[1]:>3d}/{counts[2]:>3d}/{counts[3]:>3d} | "
                f"{queue:5d} | {wait_sum:7.1f} | {reward:+7.3f}"
            )
    except KeyboardInterrupt:
        print("\nDemo stopped by user.")
    finally:
        env.close()
        print("SUMO-GUI closed cleanly.")


if __name__ == "__main__":
    run_gui_demo()
