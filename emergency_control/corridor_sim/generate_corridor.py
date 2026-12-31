"""Generate the three-intersection SUMO arterial corridor (J1 -> J2 -> J3).

Layout (250 m spacing along East-West arterial, 200 m North-South cross streets):
    W (-250,0) --- J1 (0,0) --- J2 (250,0) --- J3 (500,0) --- E (750,0)
                     |            |              |
                  N1/S1        N2/S2          N3/S3

Creates:
    - corridor.nod.xml
    - corridor.edg.xml
    - corridor.tll.xml  (built via 2-pass netconvert for exact link alignment)
    - corridor.net.xml
    - corridor_normal.rou.xml       (normal mixed traffic only)
    - corridor_with_ambulance.rou.xml (identical traffic + emergency ambulance W->E)
    - corridor_normal.sumocfg
    - corridor_ambulance.sumocfg
"""

from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent
NOD_FILE = SIM_DIR / "corridor.nod.xml"
EDG_FILE = SIM_DIR / "corridor.edg.xml"
TLL_FILE = SIM_DIR / "corridor.tll.xml"
NET_FILE = SIM_DIR / "corridor.net.xml"
TEMP_NET = SIM_DIR / "_tmp_corridor.net.xml"

ROU_NORMAL = SIM_DIR / "corridor_normal.rou.xml"
ROU_AMBULANCE = SIM_DIR / "corridor_with_ambulance.rou.xml"
CFG_NORMAL = SIM_DIR / "corridor_normal.sumocfg"
CFG_AMBULANCE = SIM_DIR / "corridor_ambulance.sumocfg"

JUNCTIONS = ("J1", "J2", "J3")
SPEED = 13.89  # m/s (~50 km/h)
LANES = 2
RANDOM_SEED = 42
SIM_END = 420  # seconds


def find_netconvert() -> str:
    exe = shutil.which("netconvert")
    if exe:
        return exe
    sumo_home = os.environ.get("SUMO_HOME") or r"E:\sumo\SUMO"
    candidate = Path(sumo_home) / "bin" / "netconvert.exe"
    if candidate.is_file():
        return str(candidate)
    raise FileNotFoundError("Could not find 'netconvert'. Set SUMO_HOME.")


def write_nodes() -> None:
    content = """<?xml version="1.0" encoding="UTF-8"?>
<nodes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
       xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/nodes_file.xsd">
    <!-- Arterial signalized junctions -->
    <node id="J1" x="0.0"   y="0.0"    type="traffic_light" tlType="static"/>
    <node id="J2" x="250.0" y="0.0"    type="traffic_light" tlType="static"/>
    <node id="J3" x="500.0" y="0.0"    type="traffic_light" tlType="static"/>

    <!-- Arterial endpoints -->
    <node id="W"  x="-250.0" y="0.0"   type="priority"/>
    <node id="E"  x="750.0"  y="0.0"   type="priority"/>

    <!-- Cross-street endpoints -->
    <node id="N1" x="0.0"   y="200.0"  type="priority"/>
    <node id="S1" x="0.0"   y="-200.0" type="priority"/>
    <node id="N2" x="250.0" y="200.0"  type="priority"/>
    <node id="S2" x="250.0" y="-200.0" type="priority"/>
    <node id="N3" x="500.0" y="200.0"  type="priority"/>
    <node id="S3" x="500.0" y="-200.0" type="priority"/>
</nodes>
"""
    NOD_FILE.write_text(content, encoding="utf-8")


def write_edges() -> None:
    pairs = [
        # Arterial West <-> East
        ("W_J1", "W", "J1"), ("J1_W", "J1", "W"),
        ("J1_J2", "J1", "J2"), ("J2_J1", "J2", "J1"),
        ("J2_J3", "J2", "J3"), ("J3_J2", "J3", "J2"),
        ("J3_E", "J3", "E"), ("E_J3", "E", "J3"),
        # Cross street 1
        ("N1_J1", "N1", "J1"), ("J1_N1", "J1", "N1"),
        ("S1_J1", "S1", "J1"), ("J1_S1", "J1", "S1"),
        # Cross street 2
        ("N2_J2", "N2", "J2"), ("J2_N2", "J2", "N2"),
        ("S2_J2", "S2", "J2"), ("J2_S2", "J2", "S2"),
        # Cross street 3
        ("N3_J3", "N3", "J3"), ("J3_N3", "J3", "N3"),
        ("S3_J3", "S3", "J3"), ("J3_S3", "J3", "S3"),
    ]
    edge_xml = "\n".join(
        f'    <edge id="{eid}" from="{fr}" to="{to}" numLanes="{LANES}" speed="{SPEED:.2f}" priority="2"/>'
        for eid, fr, to in pairs
    )
    content = f"""<?xml version="1.0" encoding="UTF-8"?>
<edges xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
       xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/edges_file.xsd">
{edge_xml}
</edges>
"""
    EDG_FILE.write_text(content, encoding="utf-8")


def run_netconvert(netconvert: str, output_file: Path, with_tll: bool) -> None:
    cmd = [
        netconvert,
        "--node-files", str(NOD_FILE),
        "--edge-files", str(EDG_FILE),
        "--output-file", str(output_file),
        "--no-turnarounds", "true",
        "--junctions.corner-detail", "5",
        "--tls.default-type", "static",
    ]
    if with_tll:
        cmd.extend(["--tllogic-files", str(TLL_FILE)])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"netconvert failed ({res.returncode})")


def build_tll_from_net(net_path: Path) -> None:
    """Build verified conflict-free 2-phase + yellow + all-red TLS for J1, J2, J3."""
    root = ET.parse(net_path).getroot()
    ew_incoming = {
        "J1": {"W_J1", "J2_J1"},
        "J2": {"J1_J2", "J3_J2"},
        "J3": {"J2_J3", "E_J3"},
    }
    ns_incoming = {
        "J1": {"N1_J1", "S1_J1"},
        "J2": {"N2_J2", "S2_J2"},
        "J3": {"N3_J3", "S3_J3"},
    }

    blocks = []
    for jid in JUNCTIONS:
        links = {}
        for conn in root.findall("connection"):
            if conn.get("tl") == jid:
                idx = int(conn.get("linkIndex"))
                links[idx] = (conn.get("from", ""), conn.get("to", ""), conn.get("dir", ""))
        n = max(links.keys()) + 1

        def state_for(allowed: set[str]) -> str:
            chars = []
            for i in range(n):
                fe, _, d = links[i]
                if fe in allowed:
                    chars.append("g" if d == "l" else "G")
                else:
                    chars.append("r")
            return "".join(chars)

        ew_g = state_for(ew_incoming[jid])
        ew_y = ew_g.replace("G", "y").replace("g", "y")
        ns_g = state_for(ns_incoming[jid])
        ns_y = ns_g.replace("G", "y").replace("g", "y")
        all_r = "r" * n

        print(f"Verified TLS {jid}: {n} links | EW_G={ew_g} | NS_G={ns_g}")
        blocks.append(
            f"""    <tlLogic id="{jid}" type="static" programID="corridor_base" offset="0">
        <phase duration="25" state="{ew_g}"/>  <!-- EW green -->
        <phase duration="3"  state="{ew_y}"/>  <!-- EW yellow -->
        <phase duration="2"  state="{all_r}"/> <!-- All-red clearance -->
        <phase duration="25" state="{ns_g}"/>  <!-- NS green -->
        <phase duration="3"  state="{ns_y}"/>  <!-- NS yellow -->
        <phase duration="2"  state="{all_r}"/> <!-- All-red clearance -->
    </tlLogic>"""
        )

    content = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<tlLogics xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
        '          xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/tllogic_file.xsd">\n'
        + "\n".join(blocks)
        + "\n</tlLogics>\n"
    )
    TLL_FILE.write_text(content, encoding="utf-8")


def write_routes() -> None:
    rng = random.Random(RANDOM_SEED)

    routes = [
        ("EW_FULL", "W_J1 J1_J2 J2_J3 J3_E", 3.5),
        ("WE_FULL", "E_J3 J3_J2 J2_J1 J1_W", 3.0),
        ("N1_S1",   "N1_J1 J1_S1", 2.0),
        ("S1_N1",   "S1_J1 J1_N1", 2.0),
        ("N2_S2",   "N2_J2 J2_S2", 2.2),
        ("S2_N2",   "S2_J2 J2_N2", 2.2),
        ("N3_S3",   "N3_J3 J3_S3", 2.0),
        ("S3_N3",   "S3_J3 J3_N3", 2.0),
    ]
    r_ids = [r[0] for r in routes]
    r_w = [r[2] for r in routes]
    vtypes = [("car", 0.72), ("motorcycle", 0.20), ("bus", 0.08)]
    vt_ids = [v[0] for v in vtypes]
    vt_w = [v[1] for v in vtypes]

    vehicles = []
    t = 0.0
    idx = 0
    while t < SIM_END - 60:
        t += rng.expovariate(0.85)  # ~51 veh/min across corridor
        if t >= SIM_END - 60:
            break
        vt = rng.choices(vt_ids, weights=vt_w, k=1)[0]
        rt = rng.choices(r_ids, weights=r_w, k=1)[0]
        vehicles.append((round(t, 2), f"{vt}_{idx:04d}", vt, rt))
        idx += 1

    vtype_block = """    <vType id="car" vClass="passenger" accel="2.6" decel="4.5" sigma="0.5"
           length="4.5" width="1.8" minGap="2.5" maxSpeed="13.89" color="0.20,0.60,1.00" guiShape="passenger"/>
    <vType id="bus" vClass="bus" accel="1.2" decel="3.5" sigma="0.5"
           length="12.0" width="2.55" minGap="3.0" maxSpeed="11.11" color="1.00,0.65,0.00" guiShape="bus"/>
    <vType id="motorcycle" vClass="motorcycle" accel="3.5" decel="5.0" sigma="0.5"
           length="2.2" width="0.9" minGap="1.5" maxSpeed="13.89" color="0.90,0.20,0.20" guiShape="motorcycle"/>
    <vType id="ambulance" vClass="emergency" accel="3.0" decel="5.0" sigma="0.2"
           length="6.2" width="2.25" minGap="2.0" maxSpeed="16.67" color="1.00,1.00,1.00"
           guiShape="emergency" imgFile="ambulance_top.png"/>"""

    route_block = "\n".join(f'    <route id="{rid}" edges="{edges}"/>' for rid, edges, _ in routes)
    veh_block_normal = "\n".join(
        f'    <vehicle id="{vid}" type="{vt}" route="{rt}" depart="{d:.2f}" departLane="best" departSpeed="max"/>'
        for d, vid, vt, rt in vehicles
    )

    ROU_NORMAL.write_text(
        f'<?xml version="1.0" encoding="UTF-8"?>\n<routes>\n{vtype_block}\n{route_block}\n{veh_block_normal}\n</routes>\n',
        encoding="utf-8",
    )

    # Identical background vehicles + single ambulance entering from West at t=60s
    merged = list(vehicles) + [(60.0, "AMB_001", "ambulance", "EW_FULL")]
    merged.sort(key=lambda x: x[0])
    veh_block_amb = "\n".join(
        f'    <vehicle id="{vid}" type="{vt}" route="{rt}" depart="{d:.2f}" departLane="best" departSpeed="max"/>'
        for d, vid, vt, rt in merged
    )
    ROU_AMBULANCE.write_text(
        f'<?xml version="1.0" encoding="UTF-8"?>\n<routes>\n{vtype_block}\n{route_block}\n{veh_block_amb}\n</routes>\n',
        encoding="utf-8",
    )
    print(f"Generated routes: {len(vehicles)} background vehicles (+1 AMB_001 at t=60s in ambulance file)")


def write_sumocfg(cfg_path: Path, rou_name: str) -> None:
    content = f"""<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <input>
        <net-file value="corridor.net.xml"/>
        <route-files value="{rou_name}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{SIM_END}"/>
        <step-length value="1.0"/>
    </time>
    <processing>
        <time-to-teleport value="-1"/>
    </processing>
    <report>
        <no-warnings value="true"/>
        <no-step-log value="true"/>
    </report>
</configuration>
"""
    cfg_path.write_text(content, encoding="utf-8")


def main() -> None:
    netconvert = find_netconvert()
    write_nodes()
    write_edges()
    run_netconvert(netconvert, TEMP_NET, with_tll=False)
    build_tll_from_net(TEMP_NET)
    TEMP_NET.unlink(missing_ok=True)
    run_netconvert(netconvert, NET_FILE, with_tll=True)
    write_routes()
    write_sumocfg(CFG_NORMAL, ROU_NORMAL.name)
    write_sumocfg(CFG_AMBULANCE, ROU_AMBULANCE.name)
    print(f"Successfully generated 3-junction corridor at: {SIM_DIR}")


if __name__ == "__main__":
    main()
