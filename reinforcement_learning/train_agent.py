"""Train a DQN reinforcement learning agent for traffic signal control (CPU).

Why DQN?
    - Action space is Discrete(2): [North-South green, East-West green].
    - Observation space is a compact 19-dim continuous Box([0, 1]).
    - Off-policy DQN with experience replay is sample-efficient and stable
      for low-dimensional discrete traffic signal control on CPU.

Saves:
    - models/dqn_traffic_model.zip
    - logs/monitor.csv
    - logs/training_rewards.csv
    - ../results/rl_training_rewards.png
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from environment import LOGS_DIR, MODELS_DIR, RESULTS_DIR, make_env

MODEL_PATH = MODELS_DIR / "dqn_traffic_model"
REWARDS_CSV = LOGS_DIR / "training_rewards.csv"
REWARDS_PLOT = RESULTS_DIR / "rl_training_rewards.png"

# Training configuration (tuned for CPU on Dell Latitude 7400 i7 8th Gen)
SIM_SECONDS = 1000
DELTA_TIME = 5          # 200 RL steps per episode
NUM_EPISODES = 30       # 30 * 200 = 6,000 timesteps
TOTAL_TIMESTEPS = NUM_EPISODES * (SIM_SECONDS // DELTA_TIME)


class EpisodeMetricsCallback(BaseCallback):
    """Logs actual per-episode reward and traffic metrics during training."""

    def __init__(self, verbose: int = 1) -> None:
        super().__init__(verbose)
        self.episode_records: list[dict[str, float | int]] = []
        self._curr_reward = 0.0
        self._curr_steps = 0
        self._curr_queues: list[float] = []
        self._curr_waits: list[float] = []
        self._episode = 0

    def _on_step(self) -> bool:
        reward = float(self.locals["rewards"][0])
        done = bool(self.locals["dones"][0])
        info = self.locals["infos"][0]

        self._curr_reward += reward
        self._curr_steps += 1
        if "system_total_stopped" in info:
            self._curr_queues.append(float(info["system_total_stopped"]))
        if "system_total_waiting_time" in info:
            self._curr_waits.append(float(info["system_total_waiting_time"]))

        if done:
            self._episode += 1
            mean_q = float(np.mean(self._curr_queues)) if self._curr_queues else 0.0
            mean_w = float(np.mean(self._curr_waits)) if self._curr_waits else 0.0
            rec = {
                "episode": self._episode,
                "timesteps": self.num_timesteps,
                "episode_steps": self._curr_steps,
                "episode_reward": round(self._curr_reward, 3),
                "mean_stopped_vehicles": round(mean_q, 2),
                "mean_total_waiting_time_s": round(mean_w, 2),
            }
            self.episode_records.append(rec)
            if self.verbose:
                print(
                    f"Episode {self._episode:2d}/{NUM_EPISODES} | "
                    f"steps={self.num_timesteps:4d} | "
                    f"reward={rec['episode_reward']:+8.2f} | "
                    f"mean_stopped={mean_q:5.2f} | "
                    f"mean_wait_sum={mean_w:6.1f}s"
                )
            self._curr_reward = 0.0
            self._curr_steps = 0
            self._curr_queues.clear()
            self._curr_waits.clear()

        return True


def save_rewards_csv(records: list[dict[str, float | int]]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    with REWARDS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def save_rewards_plot(records: list[dict[str, float | int]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    episodes = [r["episode"] for r in records]
    rewards = [r["episode_reward"] for r in records]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(episodes, rewards, marker="o", linewidth=1.6, markersize=4, label="Episode Reward")
    if len(rewards) >= 5:
        kernel = np.ones(5) / 5.0
        ma = np.convolve(rewards, kernel, mode="valid")
        ax.plot(episodes[4:], ma, linewidth=2.2, label="5-Episode Moving Average")

    ax.set_title("DQN Training Reward Curve (2-Phase SUMO Traffic Signal)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Episode Reward")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(REWARDS_PLOT, dpi=150)
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    print("Initializing SUMO-RL environment for DQN training...")
    base_env = make_env(
        use_gui=False,
        num_seconds=SIM_SECONDS,
        delta_time=DELTA_TIME,
        yellow_time=3,
        min_green=10,
        max_green=50,
        sumo_seed=42,
        fixed_ts=False,
    )
    env = Monitor(base_env, filename=str(LOGS_DIR / "monitor.csv"))

    model = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=1e-3,
        buffer_size=10_000,
        learning_starts=400,
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        target_update_interval=200,
        exploration_fraction=0.45,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        policy_kwargs={"net_arch": [64, 64]},
        seed=42,
        device="cpu",
        verbose=0,
    )

    callback = EpisodeMetricsCallback(verbose=1)
    start = time.time()
    print(f"Training DQN for {TOTAL_TIMESTEPS} timesteps ({NUM_EPISODES} episodes) on CPU...")
    try:
        model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callback)
    finally:
        env.close()

    elapsed = time.time() - start
    model.save(str(MODEL_PATH))
    save_rewards_csv(callback.episode_records)
    save_rewards_plot(callback.episode_records)

    print(f"\nTraining finished in {elapsed:.1f}s.")
    print(f"Saved model   : {MODEL_PATH}.zip")
    print(f"Saved rewards : {REWARDS_CSV}")
    print(f"Saved plot    : {REWARDS_PLOT}")


if __name__ == "__main__":
    main()
