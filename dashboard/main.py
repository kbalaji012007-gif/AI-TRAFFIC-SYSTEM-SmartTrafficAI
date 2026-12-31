"""Dashboard backend API (FastAPI + WebSocket) — Continuous Unlimited 3D SUMO Mode.

Bound to 0.0.0.0:8085 (leaves port 8000 / PID 7440 completely untouched).

Key guarantees:
    - NO fixed simulation duration limit (runs continuously until user clicks STOP).
    - Separate emergency event completion from simulation completion.
    - Continuous background SUMO traffic injection across real corridor routes.
    - Repeatable emergency ambulance cycles (AMB_001, AMB_002, ...) + manual dispatch.
    - Safe START / PAUSE / RESUME / STOP / RESTART controls.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import threading
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

DASHBOARD_DIR = Path(__file__).resolve().parent
STATIC_DIR = DASHBOARD_DIR / "static"
PROJECT_ROOT = DASHBOARD_DIR.parent
DETECTION_RESULTS_DIR = PROJECT_ROOT / "ambulance_detection" / "detection_results"
CORRIDOR_STATUS_FILE = PROJECT_ROOT / "results" / "corridor_live_status.json"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

app = FastAPI(title="SmartTrafficAI Continuous Live 3D SUMO", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

EDGE_TO_APPROACHING_JUNCTION = {"W_J1": "J1", "J1_J2": "J2", "J2_J3": "J3"}
ALL_ROUTES = ["EW_FULL", "WE_FULL", "N1_S1", "S1_N1", "N2_S2", "S2_N2", "N3_S3", "S3_N3"]
BG_VTYPES = [("car", 0.72), ("motorcycle", 0.20), ("bus", 0.08)]


class _ClientRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: dict[int, str] = {}

    def add(self, ws: WebSocket, role: str) -> None:
        with self._lock:
            self._clients[id(ws)] = role

    def remove(self, ws: WebSocket) -> None:
        with self._lock:
            self._clients.pop(id(ws), None)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"total": len(self._clients), "by_role": dict(Counter(self._clients.values()))}


class _LiveStateStore:
    def __init__(self, max_events: int = 40) -> None:
        self._lock = threading.Lock()
        self.latest: dict[str, Any] = {}
        self.event_history: deque[dict[str, Any]] = deque(maxlen=max_events)

    def record_event(self, event_type: str, detail: str, sim_time: int | None = None) -> None:
        with self._lock:
            self.event_history.appendleft({
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "sim_time_s": sim_time,
                "event_type": event_type,
                "detail": detail,
            })

    def clear_events(self) -> None:
        with self._lock:
            self.event_history.clear()

    def update(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self.latest = dict(payload)

    def get(self) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        with self._lock:
            return dict(self.latest), list(self.event_history)


class _ScenarioRunner:
    """Runs an UNLIMITED continuous Stage 5 SUMO simulation until manually stopped."""

    def __init__(self, store: _LiveStateStore) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._dispatch_amb_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.store = store
        self.status: str = "IDLE"
        self.active_mode: str | None = None
        self.use_gui: bool = False
        self.repeat_interval_s: int = 120
        self.last_error: str | None = None
        self.ambulances_completed: int = 0

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(
        self,
        mode: str = "ambulance",
        gui: bool = False,
        repeat_interval: int = 120,
    ) -> tuple[bool, str]:
        if mode not in ("normal", "ambulance"):
            return False, f"Invalid mode '{mode}'. Use 'normal' or 'ambulance'."
        with self._lock:
            if self.is_running():
                return False, f"Simulation '{self.active_mode}' is already running."
            self._stop_event.clear()
            self._pause_event.clear()
            self._dispatch_amb_event.clear()
            self.store.clear_events()
            self.store.update({})
            self.active_mode = mode
            self.use_gui = gui
            self.repeat_interval_s = max(0, int(repeat_interval))
            self.ambulances_completed = 0
            self.status = "RUNNING"
            self.last_error = None
            self.store.record_event(
                "SIMULATION_STARTED",
                f"Continuous {'SUMO-GUI' if gui else 'SUMO'} started (mode={mode}, repeat_amb={self.repeat_interval_s}s)",
                sim_time=0,
            )
            self._thread = threading.Thread(target=self._run, args=(mode, gui), daemon=True)
            self._thread.start()
            return True, f"Started continuous {'SUMO-GUI' if gui else 'SUMO'} simulation ({mode})"

    def pause(self) -> tuple[bool, str]:
        if not self.is_running():
            return False, "No simulation is running."
        self._pause_event.set()
        self.status = "PAUSED"
        self.store.record_event("SIMULATION_PAUSED", "Paused by user (SUMO connection preserved)")
        return True, "Simulation paused."

    def resume(self) -> tuple[bool, str]:
        if not self.is_running():
            return False, "No simulation is running."
        self._pause_event.clear()
        self.status = "RUNNING"
        self.store.record_event("SIMULATION_RESUMED", "Resumed by user")
        return True, "Simulation resumed."

    def stop(self) -> tuple[bool, str]:
        with self._lock:
            if not self.is_running():
                return False, "No simulation is currently running."
            self._pause_event.clear()
            self._stop_event.set()
            thread = self._thread
        if thread is not None:
            thread.join(timeout=6.0)
        return True, "Simulation stopped safely."

    def restart(self, mode: str = "ambulance", gui: bool = False, repeat_interval: int = 120) -> tuple[bool, str]:
        self.stop()
        time.sleep(0.3)
        return self.start(mode=mode, gui=gui, repeat_interval=repeat_interval)

    def dispatch_ambulance(self) -> tuple[bool, str]:
        if not self.is_running():
            return False, "Start the simulation before dispatching an ambulance."
        self._dispatch_amb_event.set()
        return True, "Ambulance dispatch queued for next SUMO step."

    def _run(self, mode: str, gui: bool) -> None:
        if not os.environ.get("SUMO_HOME"):
            default_sumo = r"E:\sumo\SUMO"
            if Path(default_sumo).is_dir():
                os.environ["SUMO_HOME"] = default_sumo
                os.environ["PATH"] = f"{default_sumo}\\bin;" + os.environ.get("PATH", "")

        import traci
        from emergency_control.corridor_controller import (
            CORRIDOR_SIM_DIR,
            CorridorController,
            JUNCTIONS,
            JUNCTION_EW_INCOMING,
            upcoming_junctions_from_route,
        )

        sumo_bin = "sumo-gui" if gui else "sumo"
        cfg = "corridor_ambulance.sumocfg" if mode == "ambulance" else "corridor_normal.sumocfg"
        # Override --end -1 so SUMO runs INDEFINITELY without terminating at 420 s!
        cmd = [sumo_bin, "-c", str(CORRIDOR_SIM_DIR / cfg), "--end", "-1"]
        if gui:
            cmd.extend(["--start", "--delay", "200"])

        rng = random.Random(42)
        vt_ids = [v[0] for v in BG_VTYPES]
        vt_w = [v[1] for v in BG_VTYPES]

        ctrl = CorridorController()
        started_traci = False
        bg_counter = 1000
        amb_counter = 1  # AMB_001 comes from route file in ambulance mode
        active_amb_id: str | None = None
        last_amb_exit_t: int | None = None
        announced_priority: set[str] = set()
        announced_released: set[str] = set()
        last_road_id: str | None = None
        t = 0

        try:
            traci.start(cmd)
            started_traci = True

            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    time.sleep(0.15)
                    continue

                veh_ids = traci.vehicle.getIDList()

                # Continuous background traffic spawning after route file's initial window (t >= 340)
                if t >= 340 and len(veh_ids) < 55 and rng.random() < 0.72:
                    vt = rng.choices(vt_ids, weights=vt_w, k=1)[0]
                    rt = rng.choice(ALL_ROUTES)
                    vid = f"live_{vt}_{bg_counter}"
                    bg_counter += 1
                    try:
                        traci.vehicle.add(vid, rt, typeID=vt, depart="now", departLane="best", departSpeed="max")
                    except traci.TraCIException:
                        pass

                # Manual OR scheduled repeat ambulance dispatch (only when no active ambulance)
                should_repeat = (
                    mode == "ambulance"
                    and self.repeat_interval_s > 0
                    and active_amb_id is None
                    and last_amb_exit_t is not None
                    and (t - last_amb_exit_t) >= self.repeat_interval_s
                )
                if active_amb_id is None and (self._dispatch_amb_event.is_set() or should_repeat):
                    self._dispatch_amb_event.clear()
                    amb_counter += 1
                    new_amb = f"AMB_{amb_counter:03d}"
                    try:
                        traci.vehicle.add(
                            new_amb, "EW_FULL", typeID="ambulance",
                            depart="now", departLane="best", departSpeed="max",
                        )
                        self.store.record_event(
                            "AMBULANCE_DISPATCHED",
                            f"Injected {new_amb} on EW_FULL (continuous cycle)",
                            sim_time=t,
                        )
                    except traci.TraCIException:
                        pass

                # Automatically detect ANY active emergency ambulance vehicle in TraCI
                if active_amb_id is None:
                    for vid in veh_ids:
                        if vid.startswith("AMB_") or traci.vehicle.getTypeID(vid) == "ambulance":
                            active_amb_id = vid
                            announced_priority.clear()
                            announced_released.clear()
                            last_road_id = None
                            route_now = list(traci.vehicle.getRoute(vid))
                            road_now = traci.vehicle.getRoadID(vid)
                            ctrl.validator.reset()
                            ctrl.active_ambulance_id = vid
                            ctrl.submit_confirmed_event({
                                "event_type": "AMBULANCE_DETECTED",
                                "status": "EMERGENCY_DETECTED",
                                "confidence": 1.0,
                                "consecutive_frames": 3,
                                "source": "sumo_traci_continuous",
                                "frame_index": t,
                                "ambulance_id": vid,
                                "direction": "east",
                                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            })
                            self.store.record_event(
                                "AMBULANCE_DETECTED",
                                f"{vid} detected on {road_now} | route={' -> '.join(route_now)}",
                                sim_time=t,
                            )
                            break

                snap = ctrl.step_with_traci(t)
                traci.simulationStep()

                # Read live real telemetry for active vehicles (capped at 160 for smooth browser RAM/CPU)
                veh_ids_after = traci.vehicle.getIDList()
                live_vehicles: list[dict[str, Any]] = []
                for vid in veh_ids_after[:160]:
                    vx, vy = traci.vehicle.getPosition(vid)
                    live_vehicles.append({
                        "id": vid,
                        "type": traci.vehicle.getTypeID(vid),
                        "x": round(float(vx), 2),
                        "y": round(float(vy), 2),
                        "angle": round(float(traci.vehicle.getAngle(vid)), 1),
                        "speed": round(float(traci.vehicle.getSpeed(vid)), 2),
                        "road": traci.vehicle.getRoadID(vid),
                    })

                amb_pos = None
                amb_road = None
                amb_speed = None
                curr_j = None
                next_j = None
                upcoming = []

                if active_amb_id and active_amb_id in veh_ids_after:
                    x, y = traci.vehicle.getPosition(active_amb_id)
                    amb_pos = {"x": round(x, 1), "y": round(y, 1)}
                    amb_road = traci.vehicle.getRoadID(active_amb_id)
                    amb_speed = round(float(traci.vehicle.getSpeed(active_amb_id)), 2)
                    route_live = list(traci.vehicle.getRoute(active_amb_id))
                    upcoming = upcoming_junctions_from_route(route_live, amb_road)
                    curr_j = EDGE_TO_APPROACHING_JUNCTION.get(amb_road) or (
                        amb_road.strip(":").split("_")[0] if amb_road.startswith(":") else None
                    )
                    next_j = upcoming[0] if upcoming else None
                    if amb_road != last_road_id and not amb_road.startswith(":"):
                        last_road_id = amb_road
                        self.store.record_event(
                            "AMBULANCE_MOVED",
                            f"{active_amb_id} entered {amb_road} ({amb_pos['x']}, {amb_pos['y']})",
                            sim_time=t,
                        )
                elif active_amb_id:
                    # Emergency event completed — release priority, keep SUMO running continuously!
                    finished_id = active_amb_id
                    active_amb_id = None
                    last_amb_exit_t = t
                    self.ambulances_completed += 1
                    ctrl.active_ambulance_id = None
                    ctrl.active_route = None
                    ctrl.active_event = None
                    ctrl.corridor_status = "INACTIVE"
                    ctrl.emergency_request_status = "COMPLETED_AND_RELEASED"
                    self.store.record_event(
                        "AMBULANCE_EXITED_CORRIDOR",
                        f"{finished_id} exited corridor (completed={self.ambulances_completed}); normal traffic continues",
                        sim_time=t,
                    )

                for jid in JUNCTIONS:
                    jinfo = snap["junctions"][jid]
                    jinfo["vehicle_count"] = sum(
                        traci.edge.getLastStepVehicleNumber(e) for e in JUNCTION_EW_INCOMING[jid]
                    )
                    if jinfo["priority_active"] and jid not in announced_priority:
                        announced_priority.add(jid)
                        self.store.record_event(
                            f"{jid}_PRIORITY_ACTIVATED",
                            f"{jid} emergency priority active ({jinfo['phase_name']})",
                            sim_time=t,
                        )
                    if jid in announced_priority and not jinfo["priority_active"] and jid not in announced_released:
                        announced_released.add(jid)
                        self.store.record_event(
                            f"{jid}_PRIORITY_RELEASED",
                            f"{jid} released priority; returning to normal",
                            sim_time=t,
                        )

                snap["ambulance_id"] = active_amb_id
                snap["ambulance_road_id"] = amb_road
                snap["ambulance_position"] = amb_pos
                snap["ambulance_speed_mps"] = amb_speed
                snap["current_junction"] = curr_j
                snap["next_junction"] = next_j
                snap["upcoming_junctions"] = upcoming
                snap["vehicles"] = live_vehicles
                snap["vehicle_total_active"] = len(veh_ids_after)
                snap["ambulances_completed"] = self.ambulances_completed
                snap["repeat_interval_s"] = self.repeat_interval_s
                snap["emergency_status"] = (
                    "EMERGENCY_ACTIVE" if snap["corridor_activation_status"] == "ACTIVE" else "NORMAL"
                )

                self.store.update(snap)
                # Write live JSON file periodically (every 5 sim-seconds) to reduce disk I/O
                if t % 5 == 0:
                    ctrl.write_live_status(snap)

                t += 1
                time.sleep(0.18 if gui else 0.08)

            self.store.record_event("SIMULATION_STOPPED", f"Stopped cleanly by user at t={t}s", sim_time=t)
        except Exception as exc:
            self.last_error = str(exc)
            self.status = "ERROR"
            self.store.record_event("SIMULATION_ERROR", str(exc), sim_time=t)
        finally:
            if started_traci:
                try:
                    traci.close()
                except Exception:
                    pass
            ctrl.close()
            if self.status != "ERROR":
                self.status = "IDLE"
            self.active_mode = None


clients = _ClientRegistry()
state_store = _LiveStateStore(max_events=40)
runner = _ScenarioRunner(state_store)


def _load_latest_status() -> dict[str, Any]:
    live_snap, history = state_store.get()
    corridor = live_snap
    if not corridor and CORRIDOR_STATUS_FILE.is_file():
        try:
            corridor = json.loads(CORRIDOR_STATUS_FILE.read_text(encoding="utf-8"))
        except Exception:
            corridor = {}

    summary_path = DETECTION_RESULTS_DIR / "yolo11n_video_detection_summary.json"
    total_vehicles = None
    if summary_path.is_file():
        try:
            total_vehicles = json.loads(summary_path.read_text(encoding="utf-8")).get("total_vehicle_detections")
        except Exception:
            total_vehicles = None

    junctions = corridor.get("junctions", {})
    return {
        "simulation_status": runner.status,
        "simulation_time_s": corridor.get("simulation_time_s"),
        "ambulance_id": corridor.get("ambulance_id"),
        "ambulances_completed": corridor.get("ambulances_completed", runner.ambulances_completed),
        "repeat_interval_s": corridor.get("repeat_interval_s", runner.repeat_interval_s),
        "ambulance_detection_status": corridor.get("ambulance_detection_status", "NO_AMBULANCE_DETECTED"),
        "ambulance_confidence": corridor.get("ambulance_confidence"),
        "ambulance_road_id": corridor.get("ambulance_road_id"),
        "ambulance_position": corridor.get("ambulance_position"),
        "ambulance_speed_mps": corridor.get("ambulance_speed_mps"),
        "current_junction": corridor.get("current_junction"),
        "next_junction": corridor.get("next_junction"),
        "upcoming_junctions": corridor.get("upcoming_junctions", []),
        "ambulance_route": corridor.get("ambulance_route"),
        "emergency_status": corridor.get("emergency_status", "NORMAL"),
        "emergency_request_status": corridor.get("emergency_request_status", "NONE"),
        "emergency_event_timestamp": corridor.get("emergency_event_timestamp"),
        "corridor_activation_status": corridor.get("corridor_activation_status", "INACTIVE"),
        "communication_status": corridor.get("communication_status", "UNKNOWN"),
        "is_distributed_mqtt": corridor.get("is_distributed_mqtt", False),
        "total_vehicles_detected": total_vehicles,
        "vehicles": corridor.get("vehicles", []),
        "vehicle_total_active": corridor.get("vehicle_total_active", 0),
        "junctions": {"J1": junctions.get("J1"), "J2": junctions.get("J2"), "J3": junctions.get("J3")},
        "event_history": history,
        "connected_clients": clients.snapshot(),
        "scenario_runner_status": runner.status,
        "scenario_runner_error": runner.last_error,
    }


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/monitor")
def serve_monitor() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "monitor.html"))


@app.get("/mobile")
def serve_mobile() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "mobile.html"))


@app.get("/3d")
def serve_3d() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "sim3d.html"))


@app.get("/api/status")
def get_status() -> JSONResponse:
    return JSONResponse(content=_load_latest_status())


@app.post("/api/live/update")
def post_live_update(payload: dict[str, Any] = Body(...)) -> JSONResponse:
    state_store.update(payload)
    if payload.get("event_log"):
        state_store.record_event(
            payload["event_log"].get("event_type", "LIVE_EVENT"),
            payload["event_log"].get("detail", ""),
            sim_time=payload.get("simulation_time_s"),
        )
    return JSONResponse(content={"ok": True})


@app.post("/api/scenario/start")
def start_scenario(
    mode: str = Query("ambulance"),
    gui: bool = Query(False),
    repeat_interval: int = Query(120, ge=0, le=3600),
) -> JSONResponse:
    ok, msg = runner.start(mode=mode, gui=gui, repeat_interval=repeat_interval)
    return JSONResponse(status_code=200 if ok else 409, content={"ok": ok, "message": msg})


@app.post("/api/scenario/pause")
def pause_scenario() -> JSONResponse:
    ok, msg = runner.pause()
    return JSONResponse(status_code=200 if ok else 409, content={"ok": ok, "message": msg})


@app.post("/api/scenario/resume")
def resume_scenario() -> JSONResponse:
    ok, msg = runner.resume()
    return JSONResponse(status_code=200 if ok else 409, content={"ok": ok, "message": msg})


@app.post("/api/scenario/stop")
def stop_scenario() -> JSONResponse:
    ok, msg = runner.stop()
    return JSONResponse(status_code=200 if ok else 409, content={"ok": ok, "message": msg})


@app.post("/api/scenario/restart")
def restart_scenario(
    mode: str = Query("ambulance"),
    gui: bool = Query(False),
    repeat_interval: int = Query(120, ge=0, le=3600),
) -> JSONResponse:
    ok, msg = runner.restart(mode=mode, gui=gui, repeat_interval=repeat_interval)
    return JSONResponse(status_code=200 if ok else 409, content={"ok": ok, "message": msg})


@app.post("/api/ambulance/dispatch")
def dispatch_ambulance() -> JSONResponse:
    ok, msg = runner.dispatch_ambulance()
    return JSONResponse(status_code=200 if ok else 409, content={"ok": ok, "message": msg})


@app.websocket("/ws/status")
async def websocket_status(websocket: WebSocket, role: str = "client") -> None:
    await websocket.accept()
    clients.add(websocket, role)
    try:
        while True:
            await websocket.send_json(_load_latest_status())
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass
    finally:
        clients.remove(websocket)
