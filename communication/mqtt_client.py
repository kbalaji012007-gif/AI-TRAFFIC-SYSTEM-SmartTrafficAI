"""Real paho-mqtt 2.2.0 client with explicit IN_MEMORY_FALLBACK_NO_BROKER transport.

Attempts to connect to a local Mosquitto broker at `localhost:1883`.
If no broker is reachable, switches to an explicitly labelled in-process
pub/sub broker (`IN_MEMORY_FALLBACK_NO_BROKER`) and NEVER claims distributed MQTT.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import paho.mqtt.client as mqtt

FALLBACK_STATUS = "IN_MEMORY_FALLBACK_NO_BROKER"
CONNECTED_MQTT_STATUS = "MQTT_BROKER_CONNECTED"
DISCONNECTED_STATUS = "DISCONNECTED"

# Topic schema
TOPIC_EMERGENCY_EVENTS = "traffic/emergency/events"


def topic_priority(junction_id: str) -> str:
    return f"traffic/junction/{junction_id}/priority"


def topic_ack(junction_id: str) -> str:
    return f"traffic/junction/{junction_id}/ack"


def topic_status(junction_id: str) -> str:
    return f"traffic/junction/{junction_id}/status"


def make_envelope(payload: dict[str, Any], source: str, ttl_seconds: float = 30.0) -> dict[str, Any]:
    """Attach standard message_id, timestamp_utc, expires_at_utc, and source."""
    now = datetime.now(timezone.utc)
    return {
        "message_id": uuid.uuid4().hex,
        "timestamp_utc": now.isoformat(),
        "expires_at_utc": (now + timedelta(seconds=ttl_seconds)).isoformat(),
        "source": source,
        "payload": payload,
    }


def is_expired(envelope: dict[str, Any], now: datetime | None = None) -> bool:
    raw = envelope.get("expires_at_utc")
    if not raw:
        return False
    ref = now or datetime.now(timezone.utc)
    try:
        exp = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return ref > exp
    except ValueError:
        return True


def _broker_reachable(host: str, port: int, timeout: float = 0.4) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class _InMemoryBroker:
    """Thread-safe local in-memory pub/sub broker used ONLY when no Mosquitto broker runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: dict[str, list[Callable[[str, dict[str, Any]], None]]] = defaultdict(list)

    def subscribe(self, topic: str, callback: Callable[[str, dict[str, Any]], None]) -> None:
        with self._lock:
            self._subs[topic].append(callback)

    def publish(self, topic: str, envelope: dict[str, Any]) -> None:
        with self._lock:
            callbacks = list(self._subs.get(topic, []))
        for cb in callbacks:
            cb(topic, envelope)


class CorridorMQTTClient:
    """Unified pub/sub transport with dedup, TTL checks, reconnect, and fallback."""

    def __init__(
        self,
        client_id: str = "corridor_controller",
        host: str = "localhost",
        port: int = 1883,
        allow_fallback: bool = True,
        shared_fallback_broker: _InMemoryBroker | None = None,
        username: str | None = None,
        password: str | None = None,
    ) -> None:
        self.client_id = client_id
        self.host = host
        self.port = port
        self.allow_fallback = allow_fallback
        # Environment-based credentials only — never hardcoded or exposed to frontend JS
        self.username = username if username is not None else os.environ.get("MQTT_USERNAME")
        self.password = password if password is not None else os.environ.get("MQTT_PASSWORD")

        self.status: str = DISCONNECTED_STATUS
        self.is_distributed_mqtt: bool = False
        self.connected: bool = False
        self.simulated_failure: bool = False

        self._seen_message_ids: set[str] = set()
        self._handlers: dict[str, list[Callable[[str, dict[str, Any]], None]]] = defaultdict(list)
        self._mqtt_client: mqtt.Client | None = None
        self._fallback_broker: _InMemoryBroker = shared_fallback_broker or _InMemoryBroker()

        # Counters for testing & observability
        self.messages_published = 0
        self.messages_received = 0
        self.duplicates_dropped = 0
        self.expired_dropped = 0

    def connect(self) -> str:
        """Connect to real Mosquitto broker if reachable, else explicit fallback."""
        if _broker_reachable(self.host, self.port):
            client = mqtt.Client(
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                client_id=self.client_id,
            )
            if self.username:
                client.username_pw_set(self.username, self.password)
            client.reconnect_delay_set(min_delay=1, max_delay=10)
            client.on_connect = self._on_connect
            client.on_disconnect = self._on_disconnect
            client.on_message = self._on_message
            client.connect(self.host, self.port, keepalive=30)
            client.loop_start()
            self._mqtt_client = client
            self.connected = True
            self.is_distributed_mqtt = True
            self.status = CONNECTED_MQTT_STATUS
            return self.status

        if self.allow_fallback:
            self.connected = True
            self.is_distributed_mqtt = False
            self.status = FALLBACK_STATUS
            return self.status

        self.connected = False
        self.is_distributed_mqtt = False
        self.status = DISCONNECTED_STATUS
        return self.status

    def disconnect(self) -> None:
        if self._mqtt_client is not None:
            self._mqtt_client.loop_stop()
            self._mqtt_client.disconnect()
            self._mqtt_client = None
        self.connected = False
        self.status = DISCONNECTED_STATUS

    def set_simulated_failure(self, failed: bool) -> None:
        """Simulate a communication outage for safe-fallback testing."""
        self.simulated_failure = failed
        if failed:
            self.connected = False
            self.status = DISCONNECTED_STATUS
        else:
            self.connected = True
            self.status = CONNECTED_MQTT_STATUS if self.is_distributed_mqtt else FALLBACK_STATUS

    def _on_connect(self, client, userdata, flags, reason_code, properties) -> None:
        self.connected = (reason_code == 0)
        self.status = CONNECTED_MQTT_STATUS if self.connected else DISCONNECTED_STATUS
        for topic in list(self._handlers.keys()):
            client.subscribe(topic)

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties) -> None:
        self.connected = False
        self.status = DISCONNECTED_STATUS

    def _on_message(self, client, userdata, msg) -> None:
        try:
            envelope = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return
        self._dispatch(msg.topic, envelope)

    def subscribe(self, topic: str, handler: Callable[[str, dict[str, Any]], None]) -> None:
        self._handlers[topic].append(handler)
        if self.is_distributed_mqtt and self._mqtt_client is not None:
            self._mqtt_client.subscribe(topic)
        else:
            self._fallback_broker.subscribe(topic, self._dispatch)

    def publish(self, topic: str, envelope: dict[str, Any]) -> bool:
        """Publish an enveloped message. Returns False if link is down."""
        if self.simulated_failure or not self.connected:
            return False

        self.messages_published += 1
        if self.is_distributed_mqtt and self._mqtt_client is not None:
            info = self._mqtt_client.publish(topic, json.dumps(envelope))
            return info.rc == mqtt.MQTT_ERR_SUCCESS

        self._fallback_broker.publish(topic, envelope)
        return True

    def _dispatch(self, topic: str, envelope: dict[str, Any]) -> None:
        if self.simulated_failure or not self.connected:
            return

        msg_id = envelope.get("message_id")
        if msg_id:
            if msg_id in self._seen_message_ids:
                self.duplicates_dropped += 1
                return
            self._seen_message_ids.add(msg_id)

        if is_expired(envelope):
            self.expired_dropped += 1
            return

        self.messages_received += 1
        for handler in list(self._handlers.get(topic, [])):
            handler(topic, envelope)
