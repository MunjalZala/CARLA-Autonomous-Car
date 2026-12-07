"""Finds signs and road markings on the route and watches traffic at junctions.

Two sources are combined, because CARLA towns are not consistent:
  * OpenDRIVE landmarks of the HD map (stop 206, yield 205, speed limit 274)
  * sign objects placed in the world (traffic.stop, traffic.yield,
    traffic.speed_limit.NN) with their trigger area on the road
Zebra crossings come from the map's crosswalk outlines.
"""
import math

import numpy as np
import carla

import config as cfg
from planning.traffic_rules import Rule, dedupe, distance_to_polygon, point_in_polygon, split_crosswalks

STOP, YIELD, SPEED = "206", "205", "274"


def _kmh(value, unit):
    """CARLA's maps label the speed values as mph, but they are km/h (the sign objects in the
    same towns are traffic.speed_limit.30 / .60 / .90 and the Traffic Manager uses km/h)."""
    return float(value)


_CROSSWALKS = {}


def _crosswalks(amap):
    """Crosswalk outlines of the map (read once per map)."""
    if amap.name not in _CROSSWALKS:
        try:
            pts = [(p.x, p.y) for p in amap.get_crosswalks()]
        except Exception:
            pts = []
        _CROSSWALKS[amap.name] = split_crosswalks(pts)
    return _CROSSWALKS[amap.name]


def find_rules(world, amap, wps, xyz, res=cfg.ROUTE_RES):
    n = len(wps)
    xy = xyz[:, :2]
    rules = []

    def nearest(x, y, lo=0, hi=None, tol=2.5):
        hi = n if hi is None else min(hi, n)
        if hi <= lo:
            return None
        d = np.linalg.norm(xy[lo:hi] - (x, y), axis=1)
        j = int(np.argmin(d))
        return lo + j if d[j] <= tol else None

    def line_before_junction(i, look=20.0):
        """The painted stop line is where the junction starts."""
        for k in range(i, min(n, i + int(look / res))):
            if wps[k].is_junction:
                return max(k - 1, 0), wps[k].get_junction()
        return i, None

    def add(kind, i, value=0.0, source=""):
        if kind in ("stop", "yield"):
            i, junction = line_before_junction(i)
            if junction is None and source == "sign":
                return          # trigger area touched while leaving a junction: not our sign
        else:
            junction = None
        rules.append(Rule(kind, i, value, source, junction, xyz=tuple(xyz[i])))

    # 1) OpenDRIVE landmarks along the route
    seen = set()
    for i in range(0, n, 20):
        try:
            landmarks = wps[i].get_landmarks(25.0, False)
        except Exception:
            break
        for lm in landmarks:
            if lm.id in seen or lm.type not in (STOP, YIELD, SPEED):
                continue
            seen.add(lm.id)
            loc = lm.waypoint.transform.location
            j = nearest(loc.x, loc.y, i, i + 60)
            if j is None:
                continue
            if lm.type == SPEED:
                if lm.value > 0:
                    add("speed", j, _kmh(lm.value, lm.unit) / 3.6, "map")
            else:
                add("stop" if lm.type == STOP else "yield", j, source="map")

    # 2) sign objects with trigger areas
    for a in world.get_actors().filter("traffic.*"):
        tid = a.type_id
        if tid == "traffic.stop":
            kind, value = "stop", 0.0
        elif tid == "traffic.yield":
            kind, value = "yield", 0.0
        elif tid.startswith("traffic.speed_limit."):
            try:
                kind, value = "speed", float(tid.rsplit(".", 1)[1]) / 3.6
            except ValueError:
                continue
        else:
            continue
        tf, box = a.get_transform(), a.trigger_volume
        centre = tf.transform(box.location)
        reach = math.hypot(box.extent.x, box.extent.y) + 2.0
        near = np.nonzero(np.linalg.norm(xy - (centre.x, centre.y), axis=1) < reach)[0]
        inside = [int(k) for k in near
                  if box.contains(carla.Location(float(xyz[k, 0]), float(xyz[k, 1]), centre.z), tf)]
        if inside:
            add(kind, min(inside), value, "sign")

    # 3) zebra crossings painted on the road
    for poly in _crosswalks(amap):
        lo, hi = poly.min(axis=0) - 1.0, poly.max(axis=0) + 1.0
        cand = np.nonzero(np.all((xy >= lo) & (xy <= hi), axis=1))[0]
        if cand.size == 0:
            continue
        inside = cand[point_in_polygon(xy[cand, 0], xy[cand, 1], poly)]
        if inside.size:
            i = int(inside.min())
            rv = wps[i].transform.get_right_vector()
            norm = math.hypot(rv.x, rv.y) or 1.0
            rules.append(Rule("crosswalk", i, polygon=poly, xyz=tuple(xyz[i]),
                              right=(rv.x / norm, rv.y / norm)))

    return dedupe(rules)


def score(rules):
    """How interesting a route is for showing traffic rules."""
    w = {"stop": 3.0, "yield": 4.0, "crosswalk": 1.0, "speed": 0.5}
    return sum(w[r.kind] for r in rules)


class TrafficWatcher:
    """Other vehicles and pedestrians, read from the simulator a few times per second."""

    def __init__(self, world, amap, ignore_ids=()):
        self.world, self.amap = world, amap
        self.ignore = set(ignore_ids)
        self.vehicles, self.walkers = [], []
        self._frame = -10

    def refresh(self, frame, every=3):
        if frame - self._frame < every:
            return
        self._frame = frame
        actors = self.world.get_actors()
        self.vehicles = [(a.id, a.get_location(), a.get_velocity())
                         for a in actors.filter("vehicle.*") if a.id not in self.ignore]
        self.walkers = [(a.get_location(), a.get_velocity())
                        for a in actors.filter("walker.pedestrian.*")]

    def junction_busy(self, rule, wps, strict=True):
        """Traffic inside the junction, or (strict) about to enter it from another road."""
        if rule.junction is None:
            return False
        bb = rule.junction.bounding_box
        c, e = bb.location, bb.extent
        own = wps[rule.idx]
        for _, loc, vel in self.vehicles:
            dx, dy = loc.x - c.x, loc.y - c.y
            v = math.hypot(vel.x, vel.y)
            if abs(dx) < e.x + 1.0 and abs(dy) < e.y + 1.0:
                if v > 0.3:
                    return True
                continue
            if not strict or v < 1.0:
                continue
            gap = max(math.hypot(dx, dy) - max(e.x, e.y), 0.0)
            approaching = vel.x * -dx + vel.y * -dy > 0
            if approaching and gap < 35.0 and gap / v < cfg.YIELD_GAP_TIME:
                wp = self.amap.get_waypoint(loc)
                if wp is not None and wp.road_id == own.road_id and wp.lane_id == own.lane_id:
                    continue                              # behind us in our own lane
                return True
        return False

    def crosswalk_busy(self, rule, strict=True, margin=1.5):
        """A pedestrian on the crossing (or stepping onto it) who is in our lane or walking into it.

        strict=False (after a long wait): only pedestrians who are actually moving count,
        so someone standing still on the stripes cannot block us forever (the LiDAR and the
        emergency brake still protect anyone who is in the way).
        """
        bx, by = rule.xyz[0], rule.xyz[1]
        rx, ry = rule.right
        for loc, vel in self.walkers:
            if distance_to_polygon(loc.x, loc.y, rule.polygon) > margin:
                continue
            v = math.hypot(vel.x, vel.y)
            if not strict and v < 0.2:
                continue
            lat = (loc.x - bx) * rx + (loc.y - by) * ry      # metres right of our lane centre
            v_lat = vel.x * rx + vel.y * ry
            if abs(lat) < cfg.CROSSWALK_LANE_HALF:          # in our lane (or right at its edge)
                return True
            heading_in = lat * v_lat < 0 and abs(v_lat) > 0.2
            if heading_in and (abs(lat) - cfg.CROSSWALK_LANE_HALF) / abs(v_lat) < 4.0:
                return True                                  # will be in our lane within 4 s
        return False
