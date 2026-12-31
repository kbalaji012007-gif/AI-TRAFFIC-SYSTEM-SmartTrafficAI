# Stage 5: Intelligent Emergency Signal Control & Green Corridor

Coordinated 3-intersection SUMO prototype (`J1 → J2 → J3`) with strict per-junction safety transitions, confirmed emergency event validation, real TraCI route tracking, `paho-mqtt 2.2.0` pub/sub messaging (with explicit `IN_MEMORY_FALLBACK_NO_BROKER` fallback), and live FastAPI/WebSocket dashboard integration.

## Modules

- `corridor_sim/generate_corridor.py` — Builds the 3-junction arterial corridor (`corridor.net.xml`, normal & ambulance route files, `.sumocfg` configs) via two-pass `netconvert`.
- `event_validator.py` — Accepts only confirmed, fresh (`TTL = 30 s`), non-duplicate `AMBULANCE_DETECTED` events (`conf >= 0.60`); never fabricates direction, ID, or route.
- `signal_safety.py` — Per-junction finite-state safety machine (`min_green = 10 s`, `yellow = 3 s`, `all_red = 2 s`). Raises an exception if a direct conflicting green-to-green switch is ever attempted.
- `corridor_controller.py` — Coordinates `J1`, `J2`, `J3` using real TraCI vehicle route & road position telemetry, issues `PREEMPT`/`RELEASE` over MQTT, collects ACKs, falls back safely on link loss, and writes live status JSON to `../results/corridor_live_status.json`.
- `run_corridor_demo.py` — Headless or `sumo-gui` corridor runner (`--gui`).
- `test_stage5.py` — Automated verification suite for all 10 required scenarios, saving evidence to `../results/stage5_test_results.json`.

## Run Commands

```powershell
cd "d:\AI TRAFFIC SYSTEM\SmartTrafficAI"
.\venv\Scripts\Activate.ps1

# Run all 10 automated test scenarios
python emergency_control\test_stage5.py

# Watch the 3-intersection Green Corridor live in SUMO-GUI
python emergency_control\run_corridor_demo.py --gui
```

## Communication Note

When no local Mosquitto broker is listening on `localhost:1883`, the system uses an explicitly labelled in-process pub/sub fallback (`IN_MEMORY_FALLBACK_NO_BROKER`, `is_distributed_mqtt = False`). It never claims distributed MQTT unless connected to a real broker.
