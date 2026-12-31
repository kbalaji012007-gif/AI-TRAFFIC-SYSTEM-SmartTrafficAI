# Smart AI Traffic Signal & Intelligent Ambulance Green Corridor

A full-stack, real-time AI traffic management and emergency green-corridor prototype built with **Eclipse SUMO 1.29.0**, **SUMO-RL + Stable-Baselines3 (DQN)**, **Ultralytics YOLO11n + OpenCV**, **Paho-MQTT**, **FastAPI + WebSockets**, and a **photorealistic Three.js 3D City visualization** synced live to TraCI.

## Completed Stages

- **Stage 1 — Environment Setup**: Python 3.13.5 `venv`, CPU-only PyTorch, Eclipse SUMO 1.29.0, Git, and verified dependencies.
- **Stage 2 — Baseline SUMO Simulation (`simulation/`)**: Four-way intersection (`car`, `bus`, `motorcycle`, 108 s conflict-free fixed-time cycle, `0` collisions).
- **Stage 3 — Reinforcement Learning Controller (`reinforcement_learning/`)**: Trained DQN agent (`6,000` timesteps, `Discrete(2)`, normalized 19-dim obs) cutting average waiting time from `37.62 s` → **`8.47 s`** (`21.22 s` → `8.47 s` apples-to-apples 2-phase control).
- **Stage 4 — AI Ambulance Detection (`ambulance_detection/`)**: Dual-model pipeline combining pretrained COCO `models/yolo11n.pt` + custom-trained `models/ambulance_best.pt` (Epoch 19, val `mAP50=0.8187` / `mAP50-95=0.5770`, untouched test `mAP50=0.7463` / `mAP50-95=0.5427`) with 3-frame confirmation and timestamped JSON emergency events.
- **Stage 5 — Emergency Signal Control & Green Corridor (`emergency_control/`, `communication/`)**: Three-intersection corridor (`J1 → J2 → J3`), conflict-free safety FSM (`min_green=10 s`, `yellow=3 s`, `all_red=2 s`), `paho-mqtt 2.2.0` pub/sub (`MQTT_BROKER_CONNECTED` or explicit `IN_MEMORY_FALLBACK_NO_BROKER`). All **10/10** scenarios passed (`89 s` → **`74 s`** ambulance travel time).
- **Stage 6 & 3D Vision (`dashboard/`, `run_three_device_demo.py`)**: Multi-device FastAPI + WebSocket backend (`0.0.0.0:8085`) with continuous unlimited SUMO mode (`--end -1`, repeatable ambulance cycles, `START/PAUSE/RESUME/STOP/RESTART`), responsive `/`, `/monitor`, `/mobile` pages, and a **Three.js PBR 3D City** at `/3d` (procedural albedo/normal/roughness/AO maps, soft shadows, HDRI lighting, planar wet-road reflections, rain particles, SSS foliage, ACES Filmic tone mapping, live TraCI vehicle sync).

## Quick Start

```powershell
# 1. Activate environment
.\venv\Scripts\Activate.ps1

# 2. Launch the continuous live dashboard & 3D server (port 8085)
python run_three_device_demo.py
```

Open in your browser:
- **Main Hub & Controls**: `http://127.0.0.1:8085/`
- **Photorealistic 3D City**: `http://127.0.0.1:8085/3d`
- **Junction Monitor (Device 2)**: `http://127.0.0.1:8085/monitor`
- **Mobile Emergency View (Device 3)**: `http://127.0.0.1:8085/mobile`

## Notes

- Raw Roboflow datasets (`CC BY 4.0`, [source](https://universe.roboflow.com/indian-ambulance-vehical-detection/ambulance-detection-lqq9n-rcyne/dataset/1)) and large test videos are excluded via `.gitignore`.
- Installed models kept in `ambulance_detection/models/` (`yolo11n.pt`, `ambulance_best.pt`) and `reinforcement_learning/models/dqn_traffic_model.zip`.
- Optional local Mosquitto config template: `communication/mosquitto.conf.example` (credentials via `MQTT_USERNAME` / `MQTT_PASSWORD`).
