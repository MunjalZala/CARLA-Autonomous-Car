"""List the traffic signs, road markings and crossings each CARLA town contains.

    python tools/map_probe.py                 # all standard towns
    python tools/map_probe.py Town03_Opt      # just one
Writes the report to logs/map_probe.txt as well.
"""
import os
import sys
from collections import Counter

import carla

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import config as cfg  # noqa: E402

TOWNS = ["Town01_Opt", "Town02_Opt", "Town03_Opt", "Town04_Opt", "Town05_Opt", "Town10HD_Opt"]
NAMES = {"206": "stop", "205": "yield", "274": "speed limit", "1000001": "traffic light",
         "294": "stop line", "293": "crosswalk"}


def tick(world):
    if world.get_settings().synchronous_mode:
        world.tick()
    else:
        world.wait_for_tick()


def probe(client, town, out):
    world = client.get_world()
    if not world.get_map().name.endswith(town):
        world = client.load_world(town)
    for _ in range(3):
        tick(world)
    amap = world.get_map()
    out(f"\n=== {amap.name} ===")
    lms = amap.get_all_landmarks()
    c = Counter((lm.type, NAMES.get(lm.type, lm.name), lm.value) for lm in lms)
    out(f"OpenDRIVE landmarks: {len(lms)}")
    for (t, name, value), n in sorted(c.items()):
        out(f"  type {t:<8} {name:<16} value {value:<6g} x{n}")
    actors = Counter(a.type_id for a in world.get_actors().filter("traffic.*"))
    out("Sign / light actors: " + ", ".join(f"{k} x{v}" for k, v in sorted(actors.items())))
    try:
        cw = amap.get_crosswalks()
        out(f"Crosswalk polygon points: {len(cw)}")
    except Exception as e:
        out(f"Crosswalks: n/a ({e})")


def main():
    lines = []

    def out(s):
        print(s, flush=True)
        lines.append(s)
    client = carla.Client(cfg.HOST, cfg.PORT)
    client.set_timeout(120.0)
    avail = [m.split("/")[-1] for m in client.get_available_maps()]
    out("Available maps: " + ", ".join(sorted(avail)))
    towns = sys.argv[1:] or [t for t in TOWNS if t in avail]
    for t in towns:
        try:
            probe(client, t, out)
        except Exception as e:
            out(f"\n=== {t} === failed: {e}")
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    with open(os.path.join(HERE, "logs", "map_probe.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
