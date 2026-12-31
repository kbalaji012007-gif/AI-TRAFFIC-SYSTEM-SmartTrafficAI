# Stage 5: MQTT Communication (`paho-mqtt 2.2.0`)

Implements the junction messaging layer with automatic broker detection:

- **When a local Mosquitto broker is running on `localhost:1883`**: Connects via real `paho-mqtt 2.2.0` (`status = "MQTT_BROKER_CONNECTED"`, `is_distributed_mqtt = True`).
- **When no broker is running**: Switches to an explicitly labelled in-process pub/sub fallback (`status = "IN_MEMORY_FALLBACK_NO_BROKER"`, `is_distributed_mqtt = False`). **Never claims distributed MQTT when using the fallback.**

## Topic Schema

| Topic | Direction | Purpose |
|---|---|---|
| `traffic/emergency/events` | Detector → Controller | Confirmed ambulance detection events |
| `traffic/junction/{J1,J2,J3}/priority` | Controller → Junction | `PREEMPT` / `RELEASE` requests |
| `traffic/junction/{J1,J2,J3}/ack` | Junction → Controller | Acknowledgements (`accepted`, `safety_state`) |
| `traffic/junction/{J1,J2,J3}/status` | Junction → Monitor | Signal state & mode heartbeats |

## Built-In Protections

- Standard envelope (`message_id`, `timestamp_utc`, `expires_at_utc`, `source`, `payload`).
- Duplicate `message_id` filtering (`duplicates_dropped`).
- TTL expiration filtering (`expired_dropped`).
- Automatic reconnect backoff when using a real broker.
- Simulated link failure toggle for safe-fallback verification.
