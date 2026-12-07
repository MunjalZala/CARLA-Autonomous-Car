"""Checks of the maths that need no CARLA.  Run:  python tests/test_offline.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as cfg
from interfaces import Obstacle
from perception.lane_detection import LaneDetector
from perception.obstacles import ObstacleTracker, filter_lidar, path_gap, shift_path, box_clear
from planning.global_planner import astar, curve_speed_profile
from planning.behaviour import Behaviour
from control.controllers import SpeedPID, lookahead_point, pure_pursuit
from safety.ttc_monitor import SafetyMonitor
from evaluation.events import EventLog, HOLD_FRAMES
from planning.traffic_rules import (Rule, RuleTracker, dedupe, distance_to_polygon,
                                    point_in_polygon, split_crosswalks)


def lane_image(det, centre_fn, width=3.5, dashed_right=False):
    """Synthetic segmentation image with two lane lines around centre_fn(x)."""
    tags = np.zeros((cfg.CAM_H, cfg.CAM_W), dtype=np.uint8)
    for x in np.arange(4.3, 30, 0.02):
        for side in (-1, 1):
            if side == 1 and dashed_right and int(x / 3) % 2:
                continue
            for dy in (-0.07, 0, 0.07):
                u, v = det.to_pixel(x, centre_fn(x) + side * width / 2 + dy)
                if 0 <= u < cfg.CAM_W and 0 <= v < cfg.CAM_H:
                    tags[v, u] = cfg.ROADLINE_TAG
    return tags


def test_lane_straight_centred():
    det = LaneDetector()
    est = det.detect(lane_image(det, lambda x: 0.0))
    assert est.valid and est.confidence == 1.0
    assert abs(est.offset) < 0.1 and abs(est.heading) < 0.02, est


def test_lane_car_right_of_centre():
    det = LaneDetector()
    est = det.detect(lane_image(det, lambda x: -0.5))     # lane centre 0.5 m to our left
    assert est.valid and abs(est.offset - 0.5) < 0.12, est
    assert abs(est.centre_at(10.0) + 0.5) < 0.12


def test_lane_curve_right_and_dashes():
    det = LaneDetector()
    est = det.detect(lane_image(det, lambda x: 0.004 * x * x, dashed_right=True))
    assert est.valid and est.centre_at(20.0) > 1.0, est
    assert abs(est.centre_at(20.0) - 1.6) < 0.4, est.centre_at(20.0)


def test_lane_nothing_visible():
    det = LaneDetector()
    assert not det.detect(np.zeros((cfg.CAM_H, cfg.CAM_W), dtype=np.uint8)).valid


def test_pure_pursuit_signs():
    max_steer = math.radians(70)
    assert pure_pursuit((8.0, 0.0), max_steer) == 0.0
    assert pure_pursuit((8.0, 1.0), max_steer) > 0        # target on the right -> steer right
    assert pure_pursuit((8.0, -1.0), max_steer) < 0
    path = np.stack([np.arange(0, 40.0), np.zeros(40)], axis=1)
    assert lookahead_point(path, 6.0) == (6.0, 0.0)


def test_shift_path():
    path = np.stack([np.arange(0, 20.0), np.zeros(20)], axis=1)
    assert np.allclose(shift_path(path, 3.5)[:, 1], 3.5)   # + = right = +y
    # path heading to the right (+y): its right-hand side is -x
    path = np.stack([np.zeros(20), np.arange(0, 20.0)], axis=1)
    assert np.allclose(shift_path(path, 2.0)[:, 0], -2.0)


def test_path_gap():
    path = np.stack([np.arange(0, 60.0), np.zeros(60)], axis=1)
    car = np.array([[20.0, y] for y in np.linspace(-0.9, 0.9, 10)])
    assert abs(path_gap(car, path) - (20.0 - cfg.CAR_FRONT)) < 0.05
    beside = car + np.array([0.0, 3.5])
    assert path_gap(beside, path) == float("inf")
    assert path_gap(beside, shift_path(path, 3.5)) < 20
    # curved path: obstacle straight ahead is NOT on a path that turns away
    ang = np.linspace(0, math.pi / 2, 40)
    curve = np.stack([15 * np.sin(ang), 15 * (1 - np.cos(ang))], axis=1)
    wall = np.array([[25.0, y] for y in np.linspace(-1, 1, 10)])
    assert path_gap(wall, curve) == float("inf")
    on_curve = np.array([[15 * math.sin(1.0), 15 * (1 - math.cos(1.0))]] * 3)
    assert abs(path_gap(on_curve, curve) - (15.0 - cfg.CAR_FRONT)) < 0.3
    assert box_clear(car, -5, 5, -1, 1) and not box_clear(car, 15, 25, -1, 1)


def test_filter_lidar():
    raw = np.array([[10, 0, -2.4, 1],      # road surface
                    [10, 0, -1.5, 1],      # car body
                    [0.5, 0, -1.0, 1],     # our own roof
                    [10, 0, 3.0, 1]],      # bridge
                   dtype=np.float32)
    out = filter_lidar(raw)
    assert out.shape == (1, 2) and out[0, 0] == 10


def test_tracker_and_safety():
    tr, safe = ObstacleTracker(), SafetyMonitor()
    gap, speed = 30.0, 8.0
    ob = Obstacle()
    for _ in range(40):                       # standing obstacle, we approach at 8 m/s
        ob = tr.update(gap, speed)
        gap -= speed * cfg.DT
    assert abs(ob.closing_speed - 8.0) < 0.3 and ob.lead_speed < 0.5
    assert not safe.check(ob, speed).brake    # TTC still about 1.8 s
    for _ in range(10):
        ob = tr.update(gap, speed)
        gap -= speed * cfg.DT
    assert safe.check(ob, speed).brake and safe.interventions == 1
    assert not tr.update(float("inf"), speed).found
    lead = ObstacleTracker()
    for _ in range(40):                       # car ahead at the same speed
        ob = lead.update(15.0, speed)
    assert abs(ob.lead_speed - speed) < 0.3 and ob.ttc == float("inf")


def test_astar():
    pos = {"a": (0, 0, 0), "b": (10, 0, 0), "c": (10, 10, 0), "d": (0, 10, 0), "e": (50, 50, 0)}
    edges = {"a": {"b": 10, "d": 30}, "b": {"c": 10}, "d": {"c": 10}, "c": {}}
    assert astar(edges, "a", "c", pos) == ["a", "b", "c"]
    assert astar(edges, "a", "e", pos) is None
    assert astar(edges, "a", "a", pos) == ["a"]


def test_curve_speed():
    straight = np.stack([np.arange(0, 50.0), np.zeros(50)], axis=1)
    assert np.allclose(curve_speed_profile(straight), cfg.CRUISE_SPEED)
    ang = np.linspace(0, math.pi / 2, 16)                  # 10 m radius turn
    turn = np.stack([10 * np.sin(ang), 10 * (1 - np.cos(ang))], axis=1)
    v = curve_speed_profile(np.vstack([straight[:20] - [20, 0], turn]))
    assert 3.5 < v.min() < 5.5, v.min()                    # sqrt(2 * 10) = 4.5 m/s


def test_behaviour():
    b = Behaviour()
    free = Obstacle()
    p = b.update(5.0, free, False, 8.0, 200.0, lambda: None, lambda: True)
    assert p.state == "LANE_KEEP" and p.target_speed == 8.0
    assert b.update(5.0, free, True, 8.0, 200.0, lambda: None, lambda: True).state == "STOP_LIGHT"
    lead = Obstacle(True, 12.0, 0.0, 4.0, float("inf"))
    p = b.update(6.0, lead, False, 8.0, 200.0, lambda: None, lambda: True)
    assert p.state == "FOLLOW" and p.target_speed < 6.0
    blocked = Obstacle(True, 5.5, 0.0, 0.0, float("inf"))
    for _ in range(int(cfg.AVOID_WAIT / cfg.DT) + 2):
        p = b.update(0.0, blocked, False, 8.0, 200.0, lambda: -3.5, lambda: False)
    assert p.lateral_offset == -3.5
    p = b.update(2.0, free, False, 8.0, 200.0, lambda: None, lambda: False)
    assert p.state == "AVOID" and p.target_speed <= cfg.AVOID_SPEED
    for _ in range(25):
        p = b.update(3.0, free, False, 8.0, 200.0, lambda: None, lambda: True)
    assert p.lateral_offset == 0.0
    assert b.update(0.0, free, False, 8.0, 1.0, lambda: None, lambda: True).state == "ARRIVED"


def test_pid():
    pid = SpeedPID()
    assert pid.step(8.0, 0.0)[0] > 0.5 and pid.step(8.0, 0.0)[1] == 0.0
    assert pid.step(0.0, 5.0) == (0.0, 0.5)
    pid.reset()
    assert pid.step(2.0, 8.0)[1] > 0.5


def test_event_log():
    out = []
    log = EventLog(out.append)
    for _ in range(30):
        log.update(0.0, "LANE_KEEP")
    assert out == []                                   # starting in LANE_KEEP is not news
    for _ in range(HOLD_FRAMES - 1):
        log.update(1.0, "FOLLOW")
    log.update(1.0, "LANE_KEEP")                       # a short flicker is ignored
    assert out == []
    for _ in range(HOLD_FRAMES):
        log.update(2.0, "STOP_LIGHT")
    assert len(out) == 1 and "LANE_KEEP -> STOP_LIGHT" in out[0]
    log.update(3.0, "EMERGENCY BRAKE")                 # reported immediately
    assert len(out) == 2 and "EMERGENCY BRAKE" in out[1]
    log.note(4.0, "pedestrian steps onto the road")
    text = log.summary()
    assert "STOP_LIGHT x1" in text and "EMERGENCY BRAKE x1" in text and "pedestrian" in text


def drive(tracker, idx0, speed_fn, frames, busy=lambda r, strict: False, walker=lambda r, strict: False):
    """Tiny simulation: the car moves along the route at the speed the rules allow."""
    idx, v, log = float(idx0), 8.0, []
    for _ in range(frames):
        out = tracker.update(int(idx), v, busy, walker)
        v = max(0.0, min(speed_fn(v), out.cap, out.limit, v + 3.0 * cfg.DT))
        if out.cap < v:
            v = out.cap
        if v < 0.05:
            v = 0.0
        idx += v * cfg.DT / cfg.ROUTE_RES
        log.append((idx, v, out))
    return log


def test_stop_sign_full_stop_then_go():
    tr = RuleTracker([Rule("stop", 100)])
    log = drive(tr, 40, lambda v: 8.0, 600)
    stopped = [v for idx, v, _ in log if v == 0.0]
    assert len(stopped) * cfg.DT >= cfg.STOP_SIGN_WAIT - 0.1          # full stop for 2 s
    stop_idx = min(idx for idx, v, _ in log if v == 0.0)
    assert 100 - (cfg.CAR_FRONT + 3.0) <= stop_idx <= 100 - cfg.CAR_FRONT + 0.5   # at the line
    assert log[-1][0] > 110 and tr.stats["stops"] == 1 and tr.stats["stop_violations"] == 0


def test_stop_sign_waits_for_traffic():
    tr = RuleTracker([Rule("stop", 100)])
    log = drive(tr, 60, lambda v: 8.0, int(6.0 / cfg.DT), busy=lambda r, strict: True)
    assert log[-1][1] == 0.0 and log[-1][0] < 100                     # still waiting at the line
    log = drive(tr, int(log[-1][0]), lambda v: 8.0, 200)              # traffic gone
    assert log[-1][0] > 110 and tr.stats["stops"] == 1


def test_stop_sign_gives_up_waiting_for_approaching_only():
    tr = RuleTracker([Rule("stop", 100)])
    log = drive(tr, 80, lambda v: 8.0, int((cfg.RULE_MAX_WAIT + 10) / cfg.DT),
                busy=lambda r, strict: strict)                        # only "approaching" traffic
    assert log[-1][0] > 100


def test_stop_violation_detected():
    tr = RuleTracker([Rule("stop", 100)])
    tr.update(90, 8.0, lambda r, s: False, lambda r, s: False)
    tr.update(106, 8.0, lambda r, s: False, lambda r, s: False)          # jumped past at speed
    assert tr.stats["stop_violations"] == 1


def test_yield_clear_and_busy():
    tr = RuleTracker([Rule("yield", 100)])
    log = drive(tr, 60, lambda v: 8.0, 300)
    assert min(v for idx, v, _ in log) > 1.0                          # never stopped
    assert min(v for idx, v, _ in log if 90 < idx < 100) <= cfg.YIELD_SPEED + 0.6
    assert tr.stats["yields_passed"] == 1
    tr = RuleTracker([Rule("yield", 100)])
    log = drive(tr, 60, lambda v: 8.0, int(8.0 / cfg.DT), busy=lambda r, strict: True)
    assert log[-1][1] == 0.0 and log[-1][0] < 100 and tr.stats["yields_waited"] == 1


def test_speed_limit_sign():
    tr = RuleTracker([Rule("speed", 50, value=60 / 3.6), Rule("speed", 150, value=20 / 3.6)],
                     limit=30 / 3.6)
    out = tr.update(10, 8.0, lambda r, s: False, lambda r, s: False)
    assert abs(out.limit - 30 / 3.6) < 1e-6
    out = tr.update(60, 8.0, lambda r, s: False, lambda r, s: False)
    assert abs(out.limit - min(60 / 3.6, cfg.CRUISE_SPEED)) < 1e-6    # never above our top speed
    out = tr.update(140, 8.0, lambda r, s: False, lambda r, s: False)    # braking for the 20 sign
    assert 20 / 3.6 < out.limit < cfg.CRUISE_SPEED
    out = tr.update(160, 8.0, lambda r, s: False, lambda r, s: False)
    assert abs(out.limit - 20 / 3.6) < 1e-6 and abs(tr.limit - 20 / 3.6) < 1e-6


def test_zebra_crossing():
    sq = np.array([[0, 0], [4, 0], [4, 8], [0, 8]], float)
    tr = RuleTracker([Rule("crosswalk", 100, polygon=sq)])
    log = drive(tr, 60, lambda v: 8.0, 500, walker=lambda r, strict: True)
    assert log[-1][1] == 0.0 and log[-1][0] < 100 - cfg.CAR_FRONT        # waits before the stripes
    assert tr.stats["crosswalk_stops"] == 1
    log = drive(tr, int(log[-1][0]), lambda v: 8.0, 200)
    assert log[-1][0] > 110


def test_polygon_helpers():
    sq = np.array([[0, 0], [4, 0], [4, 8], [0, 8]], float)
    assert list(point_in_polygon([2, 5, -1], [4, 4, 4], sq)) == [True, False, False]
    assert distance_to_polygon(2, 4, sq) == 0.0 and abs(distance_to_polygon(6, 4, sq) - 2) < 1e-9
    pts = [(0, 0), (1, 0), (1, 1), (0, 0), (5, 5), (6, 5), (6, 6), (5, 5)]
    assert [len(p) for p in split_crosswalks(pts)] == [3, 3]
    rules = dedupe([Rule("stop", 100, source="sign"), Rule("stop", 104, source="map"),
                    Rule("stop", 300), Rule("crosswalk", 101)])
    assert [(r.kind, r.idx) for r in rules] == [("stop", 104), ("crosswalk", 101), ("stop", 300)] or \
           sorted((r.kind, r.idx) for r in rules) == [("crosswalk", 101), ("stop", 100), ("stop", 300)]


def test_behaviour_obeys_rules():
    b = Behaviour()
    free = Obstacle()
    p = b.update(8.0, free, False, 8.0, 200.0, lambda: None, lambda: True,
                 rule_speed=3.0, rule_state="STOP_SIGN")
    assert p.state == "STOP_SIGN" and p.target_speed == 3.0
    p = b.update(8.0, free, False, 8.0, 200.0, lambda: None, lambda: True,
                 rule_speed=20.0, rule_state="YIELD")
    assert p.state == "LANE_KEEP"                                     # far away: no effect yet
    blocked = Obstacle(True, 5.5, 0.0, 0.0, float("inf"))
    for _ in range(int(2 * cfg.AVOID_WAIT / cfg.DT)):                 # queued at a stop sign:
        p = b.update(0.0, blocked, False, 8.0, 200.0, lambda: -3.5, lambda: False,
                     rule_speed=0.0, rule_state="STOP_SIGN")
    assert p.lateral_offset == 0.0                                    # no overtaking the queue


def test_closing_speed_capped_for_side_entry():
    tr, safe = ObstacleTracker(), SafetyMonitor()
    speed = 4.3                                      # 15 km/h
    ob = tr.update(22.5, speed)
    for gap in (21.0, 19.5, 18.0):                   # object sliding into the corridor
        ob = tr.update(gap, speed)
    assert ob.closing_speed <= speed + cfg.MAX_CLOSING_EXTRA + 1e-9
    assert not safe.check(ob, speed).brake           # no false emergency brake at 18 m


def test_zebra_approach_is_slow():
    sq = np.array([[0, 0], [4, 0], [4, 8], [0, 8]], float)
    tr = RuleTracker([Rule("crosswalk", 100, polygon=sq)])
    out = tr.update(70, 8.0, lambda r, s: False, lambda r, s: True)     # 27 m before, occupied
    assert out.state == "CROSSWALK" and out.cap <= cfg.CROSSWALK_APPROACH + 1e-9


def test_nav_turn_detection():
    sys.modules.setdefault("pygame", type(sys)("pygame"))            # the map drawing is not tested here
    from ui.nav_map import next_manoeuvre, turn_direction
    assert turn_direction(0, -90) == "left" and turn_direction(0, 90) == "right"
    assert turn_direction(170, -170) == "straight" and turn_direction(10, 0) == "straight"
    # straight 50 m, junction straight through, 30 m, junction turning right, then 40 m
    yaw = [0] * 50 + [0] * 10 + [0] * 30 + list(np.linspace(0, 90, 12)) + [90] * 40
    junc = [False] * 50 + [True] * 10 + [False] * 30 + [True] * 12 + [False] * 40
    kind, dist = next_manoeuvre(junc, yaw, 0)
    assert kind == "right" and dist == 90
    kind, dist = next_manoeuvre(junc, yaw, 95)                         # inside the turn
    assert kind == "arrive" and dist == len(yaw) - 1 - 95
    yaw_l = [90] * 20 + list(np.linspace(90, 0, 10)) + [0] * 20      # heading south, then east = left
    junc_l = [False] * 20 + [True] * 10 + [False] * 20
    assert next_manoeuvre(junc_l, yaw_l, 5) == ("left", 15)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"\nAll {len(tests)} offline tests passed.")


# ---- brake lights and indicators --------------------------------------------------------
class _V:
    def __init__(self, x, y): self.x, self.y = x, y


class _Loc(_V):
    pass


class _Rot:
    def __init__(self, yaw): self.yaw = yaw


class _Tf:
    def __init__(self, x, y, yaw):
        self.location, self.rotation = _Loc(x, y), _Rot(yaw)
        r = math.radians(yaw)
        self._right = _V(-math.sin(r), math.cos(r))   # CARLA: y grows to the right of +x

    def get_right_vector(self):
        return self._right


class _Wp:
    def __init__(self, x, y, yaw, junction=False, road=1, lane=-1):
        self.transform = _Tf(x, y, yaw)
        self.is_junction, self.road_id, self.lane_id = junction, road, lane


def _route(points):
    return points, [w.is_junction for w in points], [w.transform.rotation.yaw for w in points]


def test_indicators():
    from control.lights import indicator, brake_light
    res = 2.0
    # straight 60 m, then a right turn through a junction (yaw 0 -> 90), then straight on
    pts = [_Wp(i * res, 0, 0) for i in range(30)]
    pts += [_Wp(60 + i, i, 90 * i / 10, junction=True) for i in range(1, 10)]
    pts += [_Wp(70, 10 + i * res, 90) for i in range(20)]
    info = _route(pts)
    assert indicator(info, 0, res) is None                # turn still 60 m away
    assert indicator(info, 20, res) == "right"            # 20 m before the junction
    assert indicator(info, 33, res) == "right"            # inside the junction
    assert indicator(info, 45, res) is None               # turn finished
    # AVOID: moving out to the left around a parked car, then back in
    assert indicator(info, 0, res, offset_now=0.0, offset_target=-3.5) == "left"
    assert indicator(info, 0, res, offset_now=-3.5, offset_target=0.0) == "right"
    # lane change to the right-hand lane (+y is right of heading 0)
    lc = [_Wp(i * res, 0, 0, lane=-1) for i in range(10)] + [_Wp(i * res, 3.5, 0, lane=-2) for i in range(10, 30)]
    assert indicator(_route(lc), 2, res) == "right"
    assert brake_light(0.5, 5.0) and brake_light(0.0, 0.0) and not brake_light(0.0, 8.0)
