"""Local planner: picks a free neighbouring lane to drive around a blocked one.

Uses the map only to know whether a same-direction lane exists next to us, and
the LiDAR to know whether that lane is actually free.
"""
import carla

import config as cfg
from perception.obstacles import box_clear, path_gap, shift_path


def _neighbour(wp, side):
    """Same-direction driving lane on the left (-1) or right (+1) of a waypoint, or None."""
    other = wp.get_left_lane() if side < 0 else wp.get_right_lane()
    if other is None or other.lane_type != carla.LaneType.Driving:
        return None
    if other.lane_id * wp.lane_id <= 0:           # opposite direction
        return None
    if not lane_change_allowed(wp, side):          # solid line painted on the road
        return None
    return other


def lane_change_allowed(wp, side):
    """Road markings: a solid line means no lane change to that side."""
    want = carla.LaneChange.Left if side < 0 else carla.LaneChange.Right
    return wp.lane_change in (want, carla.LaneChange.Both)


def find_free_offset(route_wps, idx, points, path):
    """Lateral offset (m, + = right) of a free lane beside the route, or None."""
    ahead = [route_wps[min(idx + k, len(route_wps) - 1)] for k in (0, 10, 20, 30)]
    if any(w.is_junction for w in ahead):
        return None
    for side in (-1, 1):                           # prefer overtaking on the left
        lanes = [_neighbour(w, side) for w in ahead]
        if any(l is None for l in lanes):
            continue
        offset = side * 0.5 * (ahead[0].lane_width + lanes[0].lane_width)
        if path_gap(points, shift_path(path, offset)) < 25.0:
            continue                               # that lane is blocked too
        if not box_clear(points, -12.0, 3.0, offset - 1.3, offset + 1.3):
            continue                               # someone beside / behind us there
        return offset
    return None


def can_return(points, path, current_offset):
    """True when the original lane is free ahead of and beside the car."""
    if path_gap(points, path) < 20.0:
        return False
    return box_clear(points, -8.0, 4.0, -current_offset - 1.2, -current_offset + 1.2)
