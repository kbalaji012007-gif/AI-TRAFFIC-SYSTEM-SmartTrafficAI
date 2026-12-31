"""SUMO-RL environment factory and custom normalized observation function.

Reuses Stage 2's working simulation files WITHOUT modifying them:
    - ../simulation/network.net.xml
    - ../simulation/routes.rou.xml
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure SUMO_HOME is available even in a fresh terminal session
if not os.environ.get("SUMO_HOME"):
    default_sumo = r"E:\sumo\SUMO"
    if Path(default_sumo).is_dir():
        os.environ["SUMO_HOME"] = default_sumo
        os.environ["PATH"] = f"{default_sumo}\\bin;" + os.environ.get("PATH", "")

import numpy as np
from gymnasium import spaces
from sumo_rl import SumoEnvironment
from sumo_rl.environment.observations import ObservationFunction

from reward_functions import reset_reward_state, traffic_efficiency_reward

RL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RL_DIR.parent
SIM_DIR = PROJECT_ROOT / "simulation"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = RL_DIR / "models"
LOGS_DIR = RL_DIR / "logs"

NET_FILE = SIM_DIR / "network.net.xml"
RL_NET_FILE = RL_DIR / "rl_2phase.net.xml"
ROUTE_FILE = SIM_DIR / "routes.rou.xml"
RL_2PHASE_TLL = RL_DIR / "rl_2phase_tll.xml"

# Ordered incoming roads for consistent observation vectors
INCOMING_EDGES = ("N2C", "S2C", "E2C", "W2C")

# Normalization constants (based on 250 m x 3-lane approaches)
MAX_VEH_PER_ROAD = 40.0
MAX_QUEUE_PER_ROAD = 30.0
MAX_WAIT_PER_ROAD = 600.0  # seconds of accumulated waiting time


class TrafficObservationFunction(ObservationFunction):
    """Normalized [0, 1] observation covering all key intersection traffic metrics.

    Observation vector layout (length = 19 for a 2-phase single junction):
        - [0..1]   : One-hot current green phase (NS green, EW green)
        - [2]      : Flag = 1 if min_green + yellow_time elapsed (safe to switch)
        - [3..6]   : Normalized vehicle count per incoming road (N, S, E, W)
        - [7..10]  : Normalized halted queue length per incoming road (N, S, E, W)
        - [11..14] : Normalized traffic density per incoming road (N, S, E, W)
        - [15..18] : Normalized accumulated waiting time per incoming road (N, S, E, W)
    """

    def __init__(self, ts):
        super().__init__(ts)

    def _lane_groups(self) -> list[list[str]]:
        return [
            [lane for lane in self.ts.lanes if lane.startswith(f"{edge}_")]
            for edge in INCOMING_EDGES
        ]

    def __call__(self) -> np.ndarray:
        ts = self.ts

        # Current phase (one-hot) and min-green readiness
        phase_id = [1.0 if ts.green_phase == i else 0.0 for i in range(ts.num_green_phases)]
        min_green_ready = [
            0.0 if ts.time_since_last_phase_change < ts.min_green + ts.yellow_time else 1.0
        ]

        # Lane-level metrics from SUMO-RL / TraCI
        densities = ts.get_lanes_density()
        queues = ts.get_lanes_queue()
        waits = ts.get_accumulated_waiting_time_per_lane()

        # Map lane -> metric for clean per-road aggregation
        lane_density = dict(zip(ts.lanes, densities))
        lane_queue = dict(zip(ts.lanes, queues))
        lane_wait = dict(zip(ts.lanes, waits))

        veh_counts: list[float] = []
        road_queues: list[float] = []
        road_densities: list[float] = []
        road_waits: list[float] = []

        for lanes in self._lane_groups():
            if not lanes:
                veh_counts.append(0.0)
                road_queues.append(0.0)
                road_densities.append(0.0)
                road_waits.append(0.0)
                continue

            v_count = sum(ts.sumo.lane.getLastStepVehicleNumber(l) for l in lanes)
            q_len = sum(ts.sumo.lane.getLastStepHaltingNumber(l) for l in lanes)
            d_avg = sum(lane_density.get(l, 0.0) for l in lanes) / len(lanes)
            w_sum = sum(lane_wait.get(l, 0.0) for l in lanes)

            veh_counts.append(min(v_count / MAX_VEH_PER_ROAD, 1.0))
            road_queues.append(min(q_len / MAX_QUEUE_PER_ROAD, 1.0))
            road_densities.append(min(max(d_avg, 0.0), 1.0))
            road_waits.append(min(w_sum / MAX_WAIT_PER_ROAD, 1.0))

        obs = np.array(
            phase_id + min_green_ready + veh_counts + road_queues + road_densities + road_waits,
            dtype=np.float32,
        )
        return np.clip(obs, 0.0, 1.0)

    def observation_space(self) -> spaces.Box:
        dim = self.ts.num_green_phases + 1 + 4 * len(INCOMING_EDGES)
        return spaces.Box(
            low=np.zeros(dim, dtype=np.float32),
            high=np.ones(dim, dtype=np.float32),
        )


def make_env(
    use_gui: bool = False,
    num_seconds: int = 1000,
    delta_time: int = 5,
    yellow_time: int = 3,
    min_green: int = 10,
    max_green: int = 50,
    sumo_seed: int | str = 42,
    fixed_ts: bool = False,
    out_csv_name: str | None = None,
    tripinfo_output: str | None = None,
) -> SumoEnvironment:
    """Create a configured SUMO-RL Gymnasium environment.

    When `fixed_ts=False` (RL mode), loads `rl_2phase_tll.add.xml` at runtime
    to provide a safe 2-phase action space (NS green, EW green) with automatic
    3-second yellow transitions — without altering Stage 2's network files.
    """
    if not ROUTE_FILE.is_file():
        raise FileNotFoundError(
            f"Stage 2 routes file not found at {ROUTE_FILE}. Run Stage 2 first."
        )

    net_to_use = NET_FILE if fixed_ts else RL_NET_FILE
    if not net_to_use.is_file():
        raise FileNotFoundError(
            f"Network file not found at {net_to_use}."
        )

    extra_cmds: list[str] = []
    if tripinfo_output:
        try:
            rel_trip = os.path.relpath(Path(tripinfo_output), start=Path.cwd())
        except ValueError:
            rel_trip = Path(tripinfo_output).name
        if " " in rel_trip:
            # sumo-rl uses .split() on additional_sumo_cmd, so avoid spaces
            rel_trip = Path(tripinfo_output).name
        extra_cmds.extend(["--tripinfo-output", rel_trip])

    reset_reward_state()

    env = SumoEnvironment(
        net_file=str(net_to_use),
        route_file=str(ROUTE_FILE),
        out_csv_name=out_csv_name,
        use_gui=use_gui,
        begin_time=0,
        num_seconds=num_seconds,
        time_to_teleport=-1,
        delta_time=delta_time,
        yellow_time=yellow_time,
        min_green=min_green,
        max_green=max_green,
        single_agent=True,
        reward_fn=traffic_efficiency_reward,
        observation_class=TrafficObservationFunction,
        sumo_seed=sumo_seed,
        fixed_ts=fixed_ts,
        sumo_warnings=False,
        additional_sumo_cmd=" ".join(extra_cmds) if extra_cmds else None,
    )
    return env


if __name__ == "__main__":
    # Quick standalone smoke test: reset, inspect spaces, take 5 steps
    print("Testing SUMO-RL environment reset and stepping...")
    env = make_env(use_gui=False, num_seconds=100, sumo_seed=42)
    obs, info = env.reset()
    print(f"Action space      : {env.action_space}")
    print(f"Observation space : {env.observation_space}")
    print(f"Initial obs shape : {obs.shape} | values: {np.round(obs, 3)}")

    ts = env.traffic_signals[env.ts_ids[0]]
    print(f"Num green phases  : {ts.num_green_phases}")
    for i, ph in enumerate(ts.green_phases):
        print(f"  Phase {i}: state={ph.state}")

    for step in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(
            f"  Step {step + 1}: action={action} | reward={reward:+.4f} | "
            f"terminated={terminated} | truncated={truncated}"
        )
        if terminated or truncated:
            break
    env.close()
    print("Environment smoke test PASSED.")
