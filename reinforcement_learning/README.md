# Stage 3: Reinforcement Learning Traffic Signal Controller

This module implements a **DQN (Deep Q-Network)** reinforcement learning controller using **SUMO-RL**, **Gymnasium**, and **Stable-Baselines3** on CPU. It reuses Stage 2's road geometry and traffic demand (`../simulation/routes.rou.xml`) **without modifying any Stage 2 baseline files**.

## File Descriptions

| File | Description |
|---|---|
| `rl_2phase_tll.xml` | 2-phase conflict-free signal logic (`NS Green`, `EW Green`) with permissive left turns (`g`) |
| `rl_2phase.net.xml` | Compiled 2-phase network built from Stage 2's `.nod`/`.edg`/`.con` files (leaves Stage 2 untouched) |
| `reward_functions.py` | Composite reward function (`traffic_efficiency_reward`) balancing waiting time, queue, flow, and switch stability |
| `environment.py` | `SumoEnvironment` factory and custom 19-dim normalized `TrafficObservationFunction` |
| `fixed_time_controller.py` | Evaluates the unmodified Stage 2 4-stage fixed-time baseline with matching metrics |
| `train_agent.py` | Trains a CPU DQN agent via Stable-Baselines3 and saves model, logs, and reward curve |
| `evaluate_agent.py` | Compares Fixed-Time vs. Trained DQN on identical demand; exports CSV and Matplotlib chart |
| `rl_controller.py` | Live SUMO-GUI demonstration printing phase, vehicle counts, queue, waiting time, and reward |
| `models/dqn_traffic_model.zip` | Saved Stable-Baselines3 DQN policy |
| `logs/monitor.csv` | Stable-Baselines3 Monitor log |
| `logs/training_rewards.csv` | Per-episode reward, mean stopped vehicles, and mean total waiting time |

## Observation Space (19-dim, normalized to `[0, 1]`)

- `[0..1]` One-hot current green phase (`NS Green`, `EW Green`)
- `[2]` Min-green readiness flag (`1` when `min_green + yellow_time` has elapsed)
- `[3..6]` Vehicle count per incoming road (`N2C`, `S2C`, `E2C`, `W2C`, normalized by `40`)
- `[7..10]` Halted queue length per incoming road (normalized by `30`)
- `[11..14]` Average lane density per incoming road (from SUMO-RL)
- `[15..18]` Accumulated waiting time per incoming road (normalized by `600 s`)

## Action Space (`Discrete(2)`)

- **Action `0`**: North-South Green (`GGgrrrGGgrrr` — straight/right priority `G`, left permissive `g`)
- **Action `1`**: East-West Green (`rrrGGgrrrGGg` — straight/right priority `G`, left permissive `g`)

SUMO-RL automatically inserts a safe **3-second yellow transition** between phase changes and enforces `min_green = 10 s` and `max_green = 50 s`. No conflicting priority movements ever share green simultaneously.

## Reward Formula

$$r_t = \frac{W_{t-1} - W_t}{100} - 0.5 \cdot \frac{Q_t}{12} + 0.2 \cdot \frac{A_t}{10} - 0.3 \cdot I_{\text{early switch}}$$

- $W_t$: Total accumulated waiting time (s) across incoming lanes
- $Q_t$: Total halted vehicles (`speed < 0.1 m/s`) across incoming lanes
- $A_t$: Vehicles arriving/completing their trips in the current step
- $I_{\text{early switch}}$: `1` if the phase changed within `min_green + yellow_time + 5` seconds

## How to Run

### 1. Train the DQN Agent

```powershell
cd "d:\AI TRAFFIC SYSTEM\SmartTrafficAI"
.\venv\Scripts\Activate.ps1
cd reinforcement_learning
python train_agent.py
```

### 2. Evaluate & Compare Against Fixed-Time Baseline

```powershell
python evaluate_agent.py
```

Outputs:
- `../results/rl_vs_fixed_comparison.csv`
- `../results/rl_vs_fixed_comparison.png`

### 3. Watch the AI Control Traffic in SUMO-GUI

```powershell
python rl_controller.py
```

Click **Play** (or press `Space`) in SUMO-GUI to watch the DQN agent select phases in real time while metrics stream in the terminal.

## Known Limitations

- Single isolated intersection (no multi-junction coordination / MQTT yet).
- No emergency/ambulance vehicle detection or green-corridor preemption yet.
- Trained on one deterministic demand profile (`seed=42`, 30 episodes / 6,000 timesteps); multi-seed demand randomization and longer training are recommended before generalizing to unseen traffic patterns.
- RL uses a 2-phase permissive-left plan (`GGgrrrGGgrrr` / `rrrGGgrrrGGg`), whereas Stage 2's fixed-time baseline uses a 4-stage protected-left plan (108 s cycle).
