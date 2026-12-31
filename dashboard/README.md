# SmartTrafficAI Stage 6 Dashboard (Three-Device Live Demo)

FastAPI + WebSocket backend with offline-ready responsive interfaces for:
- **Device 1 (Main Server Hub)**: `http://10.92.101.198:8080/`
- **Device 2 (Second Laptop — Junction Monitor)**: `http://10.92.101.198:8080/monitor`
- **Device 3 (Smartphone — Emergency View)**: `http://10.92.101.198:8080/mobile`

*(Bound to `0.0.0.0:8080` so existing `PID 7440` on `127.0.0.1:8000` is completely untouched.)*

## API Endpoints

- `GET /api/status` — Real telemetry, connected WebSocket client counts, and scenario runner state.
- `WS /ws/status?role=<name>` — Live updates every `0.75 s` with automatic client reconnection.
- `POST /api/scenario/start?mode=normal|ambulance` — Runs the real Stage 5 3-junction SUMO corridor.
- `POST /api/scenario/stop` — Stops the active SUMO scenario safely.

## Windows Firewall (Run in Administrator PowerShell, LAN Subnet Only)

```powershell
New-NetFirewallRule -DisplayName "SmartTrafficAI Dashboard (LAN)" -Direction Inbound -Protocol TCP -LocalPort 8080 -RemoteAddress 10.92.101.0/24 -Action Allow
New-NetFirewallRule -DisplayName "SmartTrafficAI MQTT (LAN)" -Direction Inbound -Protocol TCP -LocalPort 1883 -RemoteAddress 10.92.101.0/24 -Action Allow
```

## Optional Real Mosquitto Broker

See `../communication/mosquitto.conf.example`. Credentials are loaded only via environment variables (`MQTT_USERNAME`, `MQTT_PASSWORD`) on the Python backend — never exposed to browser JavaScript.
