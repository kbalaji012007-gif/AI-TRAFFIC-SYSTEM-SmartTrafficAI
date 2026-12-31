"""Generate realistic multi-class traffic routes for the four-way intersection.

Creates:
    - routes.rou.xml

Includes:
    - Passenger cars (car)
    - Buses (bus)
    - Motorcycles (motorcycle)
    - All 12 valid routes (straight, right, left from N, S, E, W)
    - Deterministic seeded traffic demand over 900 seconds (15 minutes)
"""

from __future__ import annotations

import random
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent
ROU_FILE = SIM_DIR / "routes.rou.xml"

SIM_END_TIME = 900  # seconds of vehicle departures (15 min)
RANDOM_SEED = 42

# (route_id, edges_string, relative_weight)
# Higher weight on through movements, moderate on right/left turns.
ROUTES = [
    # From North
    ("N_S", "N2C C2S", 4.0),
    ("N_W", "N2C C2W", 1.5),
    ("N_E", "N2C C2E", 1.5),
    # From South
    ("S_N", "S2C C2N", 4.0),
    ("S_E", "S2C C2E", 1.5),
    ("S_W", "S2C C2W", 1.5),
    # From East
    ("E_W", "E2C C2W", 3.5),
    ("E_N", "E2C C2N", 1.3),
    ("E_S", "E2C C2S", 1.3),
    # From West
    ("W_E", "W2C C2E", 3.5),
    ("W_S", "W2C C2S", 1.3),
    ("W_N", "W2C C2N", 1.3),
]

# Vehicle class mix
VEHICLE_TYPES = [
    ("car",        0.72),
    ("motorcycle", 0.20),
    ("bus",        0.08),
]


def departure_rate_per_second(t: float) -> float:
    """Time-varying arrival rate (veh/s across all approaches) to show queuing."""
    if t < 180:
        return 0.40  # warm-up (~24 veh/min)
    if t < 600:
        return 0.72  # peak traffic (~43 veh/min)
    return 0.45      # cool-down (~27 veh/min)


def main() -> None:
    rng = random.Random(RANDOM_SEED)

    route_ids = [r[0] for r in ROUTES]
    route_weights = [r[2] for r in ROUTES]
    vtype_ids = [v[0] for v in VEHICLE_TYPES]
    vtype_weights = [v[1] for v in VEHICLE_TYPES]

    vehicles = []
    veh_idx = 0
    t = 0.0
    while t < SIM_END_TIME:
        rate = departure_rate_per_second(t)
        t += rng.expovariate(rate)
        if t >= SIM_END_TIME:
            break

        vtype = rng.choices(vtype_ids, weights=vtype_weights, k=1)[0]
        route = rng.choices(route_ids, weights=route_weights, k=1)[0]
        veh_id = f"{vtype}_{veh_idx:04d}"
        vehicles.append((round(t, 2), veh_id, vtype, route))
        veh_idx += 1

    vtype_xml = """    <!-- Vehicle types with realistic dimensions and dynamics -->
    <vType id="car" vClass="passenger" accel="2.6" decel="4.5" sigma="0.5"
           length="4.5" width="1.8" minGap="2.5" maxSpeed="13.89"
           color="0.20,0.60,1.00" guiShape="passenger"/>

    <vType id="bus" vClass="bus" accel="1.2" decel="3.5" sigma="0.5"
           length="12.0" width="2.55" minGap="3.0" maxSpeed="11.11"
           color="1.00,0.65,0.00" guiShape="bus"/>

    <vType id="motorcycle" vClass="motorcycle" accel="3.5" decel="5.0" sigma="0.5"
           length="2.2" width="0.9" minGap="1.5" maxSpeed="13.89"
           color="0.90,0.20,0.20" guiShape="motorcycle"/>"""

    route_xml = "\n".join(
        f'    <route id="{rid}" edges="{edges}"/>' for rid, edges, _ in ROUTES
    )

    veh_xml = "\n".join(
        f'    <vehicle id="{vid}" type="{vtype}" route="{route}" depart="{depart:.2f}" '
        f'departLane="best" departSpeed="max"/>'
        for depart, vid, vtype, route in vehicles
    )

    content = f"""<?xml version="1.0" encoding="UTF-8"?>
<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
        xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">
{vtype_xml}

    <!-- All 12 valid routes across the four-way intersection -->
{route_xml}

    <!-- Generated traffic demand ({len(vehicles)} vehicles over 0-{SIM_END_TIME}s, seed={RANDOM_SEED}) -->
{veh_xml}
</routes>
"""
    ROU_FILE.write_text(content, encoding="utf-8")

    counts = {vt: sum(1 for v in vehicles if v[2] == vt) for vt, _ in VEHICLE_TYPES}
    print(f"Successfully generated: {ROU_FILE}")
    print(f"Total vehicles generated: {len(vehicles)} | Breakdown: {counts}")


if __name__ == "__main__":
    main()
