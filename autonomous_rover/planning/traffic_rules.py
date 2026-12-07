"""Traffic rules from signs and road markings along the route.

Rules handled:
  stop       stop sign / STOP line: full stop at the line for 2 s, then go when the
             junction is clear
  yield      yield sign: slow down; stop at the line only if traffic is in or
             approaching the junction
  speed      speed-limit sign: drive at most at the posted limit
  crosswalk  zebra crossing painted on the road: stop before it while a
             pedestrian is on it (or about to step on it)
Solid lane lines (no lane change) are handled in planning/local_planner.py, and
turn arrows are respected automatically because routes only use legal lane
connections of the road graph.

This file is pure logic (no CARLA) so it can be tested offline. Finding the
rules on the map and watching other traffic is in planning/rule_map.py.
"""
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import config as cfg

HORIZON = 70.0            # look this far ahead for rules (m)


@dataclass
class Rule:
    kind: str                      # "stop" | "yield" | "speed" | "crosswalk"
    idx: int                       # route index of the stop line / where the rule starts
    value: float = 0.0             # speed limit in m/s (kind == "speed")
    source: str = ""               # "map" (OpenDRIVE) or "sign" (sign object in the world)
    junction: object = None        # junction after a stop / yield line (carla.Junction)
    polygon: Optional[np.ndarray] = None    # crosswalk outline, N x 2 world coordinates
    right: tuple = (0.0, 1.0)      # route's right-hand direction at the crossing (x, y)
    xyz: tuple = (0.0, 0.0, 0.0)   # world position, for drawing

    def label(self):
        if self.kind == "speed":
            return f"LIMIT {3.6 * self.value:.0f}"
        return {"stop": "STOP", "yield": "YIELD", "crosswalk": "ZEBRA"}[self.kind]


@dataclass
class RuleOutput:
    cap: float = float("inf")      # speed allowed right now because of a stop/yield/crosswalk
    state: Optional[str] = None    # STOP_SIGN | YIELD | CROSSWALK when that cap is active
    limit: float = cfg.DEFAULT_LIMIT    # speed limit to respect (m/s), incl. braking for a lower one
    next_text: str = "-"           # for the HUD, e.g. "STOP 24 m"


def braking_speed(dist, v_end=0.0, decel=cfg.RULE_DECEL):
    """Highest speed from which we can still slow to v_end within dist metres."""
    return math.sqrt(v_end * v_end + 2.0 * decel * max(dist, 0.0))


def point_in_polygon(px, py, poly):
    """Ray casting test for many points at once. poly: N x 2 (open or closed)."""
    px, py = np.asarray(px, float), np.asarray(py, float)
    inside = np.zeros(px.shape, dtype=bool)
    x0, y0 = poly[-1]
    for x1, y1 in poly:
        crosses = ((y1 > py) != (y0 > py)) & (px < (x0 - x1) * (py - y1) / ((y0 - y1) + 1e-12) + x1)
        inside ^= crosses
        x0, y0 = x1, y1
    return inside


def distance_to_polygon(px, py, poly):
    """Distance from one point to a polygon (0 inside)."""
    if point_in_polygon(np.array([px]), np.array([py]), poly)[0]:
        return 0.0
    p = np.array([px, py])
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    t = np.clip(((p - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-9), 0.0, 1.0)
    closest = a + t[:, None] * ab
    return float(np.linalg.norm(closest - p, axis=1).min())


def split_crosswalks(points):
    """CARLA returns all crosswalks as one list; each outline ends where it started."""
    polys, cur = [], []
    for p in points:
        if cur and len(cur) > 2 and math.hypot(p[0] - cur[0][0], p[1] - cur[0][1]) < 0.05:
            polys.append(np.array(cur))
            cur = []
        else:
            cur.append(p)
    if len(cur) > 2:
        polys.append(np.array(cur))
    return polys


def dedupe(rules, gap=12):
    """The same sign can come from the map and from the sign object: keep one."""
    out = []
    for r in sorted(rules, key=lambda r: (r.idx, r.source != "map")):
        if any(o.kind == r.kind and abs(o.idx - r.idx) < gap for o in out):
            continue
        out.append(r)
    return out


def new_stats():
    return {"stops": 0, "stop_violations": 0, "yields_waited": 0,
            "yields_passed": 0, "crosswalk_stops": 0}


class RuleTracker:
    """Decides, every frame, what the signs and markings ahead require."""

    def __init__(self, rules, limit=cfg.DEFAULT_LIMIT, res=cfg.ROUTE_RES, stats=None):
        self.rules = sorted(rules, key=lambda r: r.idx)
        self.res = res
        self.limit = limit
        self.done = set()               # index into self.rules
        self.wait = {}                  # seconds stopped at a line
        self.notes = []                 # messages for the event log (drained by main)
        self.stats = stats if stats is not None else new_stats()
        self._crosswalk_holding = set()

    def _dist(self, rule, idx):
        """Front bumper to the line, in metres (negative = already past)."""
        return (rule.idx - idx) * self.res - cfg.CAR_FRONT

    def update(self, idx, speed, junction_busy, crosswalk_busy, dt=cfg.DT) -> RuleOutput:
        """
        junction_busy(rule, strict) -> True if traffic is in / approaching the junction
                                       (strict=False: only count traffic already inside)
        crosswalk_busy(rule, strict) -> True if a pedestrian is on the crossing in or heading
                                       into our lane (strict=False: only moving pedestrians)
        """
        out = RuleOutput(limit=min(self.limit, cfg.CRUISE_SPEED))
        nearest = None
        for k, r in enumerate(self.rules):
            if k in self.done:
                continue
            d = self._dist(r, idx)
            if d > HORIZON:
                break

            if r.kind == "speed":
                if d <= 0.0:
                    if abs(r.value - self.limit) > 0.1:
                        self.notes.append(f"speed limit sign: now {3.6 * r.value:.0f} km/h")
                    self.limit = r.value
                    self.done.add(k)
                    out.limit = min(self.limit, cfg.CRUISE_SPEED)
                elif r.value < out.limit:          # slow down before a lower limit
                    out.limit = min(out.limit, braking_speed(d, r.value))

            elif r.kind == "stop":
                if d < -3.0:
                    if self.wait.get(k, 0.0) < cfg.STOP_SIGN_WAIT:
                        self.stats["stop_violations"] += 1
                        self.notes.append("STOP sign passed WITHOUT a full stop")
                    self.done.add(k)
                    continue
                cap = braking_speed(d - 0.5)
                if d < 3.0 and speed < 0.15:
                    w = self.wait.get(k, 0.0) + dt
                    self.wait[k] = w
                    if w >= cfg.STOP_SIGN_WAIT:
                        if junction_busy(r, w < cfg.RULE_MAX_WAIT):
                            if abs(w - cfg.STOP_SIGN_WAIT) < dt:
                                self.notes.append("STOP sign: stopped, waiting for crossing traffic")
                        else:
                            self.stats["stops"] += 1
                            self.notes.append(f"STOP sign: full stop for {w:.1f} s, junction clear, going")
                            self.done.add(k)
                            continue
                    cap = 0.0
                if cap < out.cap:
                    out.cap, out.state = cap, "STOP_SIGN"

            elif r.kind == "yield":
                if d < 0.0:                            # in the junction: never stop here
                    if k not in self.wait:
                        self.stats["yields_passed"] += 1
                        self.notes.append("YIELD sign: way was clear, passed without stopping")
                    self.done.add(k)
                    continue
                cap = braking_speed(d, cfg.YIELD_SPEED)
                if d < 25.0:
                    w = self.wait.get(k)
                    strict = w is None or w < cfg.RULE_MAX_WAIT
                    if junction_busy(r, strict):
                        if w is None:
                            self.stats["yields_waited"] += 1
                            self.notes.append("YIELD sign: traffic in the junction, giving way")
                            w = 0.0
                        self.wait[k] = w + (dt if speed < 0.15 else 0.0)
                        cap = braking_speed(d - 0.5)
                if cap < out.cap:
                    out.cap, out.state = cap, "YIELD"

            elif r.kind == "crosswalk":
                if d < 0.5:                            # on or past it: keep going
                    if d < -8.0:
                        self.done.add(k)
                    continue
                w = self.wait.get(k, 0.0)
                if crosswalk_busy(r, w < cfg.RULE_MAX_WAIT):
                    if speed < 0.15:
                        self.wait[k] = w + dt
                    if k not in self._crosswalk_holding:
                        self._crosswalk_holding.add(k)
                        self.stats["crosswalk_stops"] += 1
                        self.notes.append("ZEBRA crossing: pedestrian on it, stopping before the stripes")
                    cap = min(braking_speed(d - 1.0), cfg.CROSSWALK_APPROACH)   # creep up, then stop
                    if cap < out.cap:
                        out.cap, out.state = cap, "CROSSWALK"

            if nearest is None and r.kind != "speed":
                nearest = f"{r.label()} {max(d, 0.0):.0f} m"
        out.next_text = nearest or "-"
        return out

    def summary(self):
        s = self.stats
        return (f"Stop signs                : {s['stops']} full stops, {s['stop_violations']} violations\n"
                f"Yield signs               : {s['yields_waited']} gave way, {s['yields_passed']} way clear\n"
                f"Zebra crossings           : {s['crosswalk_stops']} stops for pedestrians")
