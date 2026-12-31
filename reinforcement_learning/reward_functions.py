"""Custom reward functions for the Smart AI Traffic Signal RL controller."""

from __future__ import annotations

# Tracks previous waiting time and phase per traffic signal instance
_prev_waiting_time: dict[str, float] = {}
_prev_green_phase: dict[str, int] = {}
_prev_departed: dict[str, int] = {}


def reset_reward_state(ts_id: str | None = None) -> None:
    """Clear stored reward history at the start of an episode."""
    if ts_id is None:
        _prev_waiting_time.clear()
        _prev_green_phase.clear()
        _prev_departed.clear()
    else:
        _prev_waiting_time.pop(ts_id, None)
        _prev_green_phase.pop(ts_id, None)
        _prev_departed.pop(ts_id, None)


def traffic_efficiency_reward(ts) -> float:
    """Composite reward encouraging low waiting times, short queues, and smooth phasing.

    Formula:
        r_t = w_wait * (W_{t-1} - W_t) / 100.0
              - w_queue * (Q_t / 12.0)
              + w_flow  * (arrived_t / 10.0)
              - w_switch * I(phase_changed_too_soon)

    Where:
        - W_t: Total accumulated waiting time (s) across all incoming lanes.
               Using (W_{t-1} - W_t) rewards reducing waiting time.
        - Q_t: Total number of halted vehicles (speed < 0.1 m/s) across incoming lanes.
        - arrived_t: Vehicles that completed their trip during this step.
        - I(phase_changed_too_soon): 1 if green phase changed before min_green + yellow_time,
               discouraging rapid unnecessary switching.

    Weights:
        w_wait   = 1.0
        w_queue  = 0.5
        w_flow   = 0.2
        w_switch = 0.3
    """
    ts_id = ts.id

    # 1. Waiting time delta (seconds)
    curr_wait = float(sum(ts.get_accumulated_waiting_time_per_lane()))
    # Detect episode reset (simulation time jumped back near start)
    if ts.env.sim_step <= ts.delta_time or ts_id not in _prev_waiting_time:
        prev_wait = curr_wait
        _prev_green_phase[ts_id] = ts.green_phase
        _prev_departed[ts_id] = 0
    else:
        prev_wait = _prev_waiting_time[ts_id]

    wait_diff = (prev_wait - curr_wait) / 100.0
    _prev_waiting_time[ts_id] = curr_wait

    # 2. Queue length penalty (normalized by 12 incoming lanes)
    total_queued = float(ts.get_total_queued())
    queue_penalty = 0.5 * (total_queued / 12.0)

    # 3. Throughput bonus (completed vehicles in the simulation)
    arrived = int(ts.sumo.simulation.getArrivedNumber())
    flow_bonus = 0.2 * (arrived / 10.0)

    # 4. Discourage frequent unnecessary switching
    switch_penalty = 0.0
    prev_phase = _prev_green_phase.get(ts_id, ts.green_phase)
    if ts.green_phase != prev_phase:
        if ts.time_since_last_phase_change < (ts.min_green + ts.yellow_time + 5):
            switch_penalty = 0.3
    _prev_green_phase[ts_id] = ts.green_phase

    reward = wait_diff - queue_penalty + flow_bonus - switch_penalty
    return float(reward)
