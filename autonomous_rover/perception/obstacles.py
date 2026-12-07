"""Obstacle detection from LiDAR.

The LiDAR sees everything (cars, pedestrians, walls), so no object classes are
needed for collision avoidance: anything solid inside the corridor the car is
about to drive through is an obstacle.
"""
import numpy as np

import config as cfg
from interfaces import Obstacle


def filter_lidar(raw):
    """Raw LiDAR points (N x 4: x fwd, y right, z up, intensity) -> N x 2 obstacle points.

    Removes the road surface, anything above the sensor and the car itself.
    """
    x, y, z = raw[:, 0], raw[:, 1], raw[:, 2]
    keep = (z > -cfg.LIDAR_Z + cfg.GROUND_CLEARANCE) & (z < cfg.OBST_MAX_HEIGHT)
    keep &= ~((np.abs(x) < 2.7) & (np.abs(y) < 1.2))
    keep &= (np.abs(x) < cfg.OBST_RANGE + 5) & (np.abs(y) < cfg.OBST_RANGE + 5)
    return raw[keep, :2]


def shift_path(path, offset):
    """Move a path (M x 2, vehicle frame) sideways by `offset` metres (+ = right)."""
    if abs(offset) < 1e-3 or len(path) < 2:
        return path
    t = np.gradient(path, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
    normal_right = np.stack([-t[:, 1], t[:, 0]], axis=1)
    return path + offset * normal_right


def path_gap(points, path, half_width=cfg.CORRIDOR_HALF_WIDTH,
             front=cfg.CAR_FRONT, max_range=cfg.OBST_RANGE):
    """Free distance from the front bumper along `path` to the first obstacle point.

    points: N x 2 obstacle points, path: M x 2 path samples (both vehicle frame,
    path ordered, starting next to the car). Returns inf when the path is clear.
    """
    if len(points) == 0 or len(path) < 2:
        return float("inf")
    lo, hi = path.min(axis=0) - half_width, path.max(axis=0) + half_width
    p = points[np.all((points >= lo) & (points <= hi), axis=1)]
    if len(p) == 0:
        return float("inf")
    seg = np.diff(path, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    # distance along the path of every sample; sample 0 is beside the car
    arc = np.concatenate([[0.0], np.cumsum(seg_len)]) + path[0, 0]
    tang = np.vstack([seg, seg[-1:]]) / np.maximum(np.append(seg_len, seg_len[-1]), 1e-6)[:, None]
    diff = p[:, None, :] - path[None, :, :]            # N x M x 2
    dist = np.linalg.norm(diff, axis=2)
    idx = np.argmin(dist, axis=1)
    rows = np.arange(len(p))
    near = dist[rows, idx] < half_width
    if not near.any():
        return float("inf")
    along = arc[idx] + np.einsum("ij,ij->i", diff[rows, idx], tang[idx])
    along = along[near]
    along = along[(along > front) & (along < max_range + front)]
    if along.size == 0:
        return float("inf")
    return float(along.min() - front)


def box_clear(points, x0, x1, y0, y1):
    """True when no obstacle point lies inside the box (vehicle frame)."""
    if len(points) == 0:
        return True
    inside = (points[:, 0] > x0) & (points[:, 0] < x1) & (points[:, 1] > y0) & (points[:, 1] < y1)
    return int(inside.sum()) < 3


class ObstacleTracker:
    """Turns the gap measured each frame into gap + closing speed + time-to-collision."""

    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self.prev_gap = None
        self.closing = 0.0

    def reset(self):
        self.prev_gap, self.closing = None, 0.0

    def update(self, gap, ego_speed, dt=cfg.DT) -> Obstacle:
        if not np.isfinite(gap):
            self.reset()
            return Obstacle()
        if self.prev_gap is None or abs(gap - self.prev_gap) > 4.0:
            self.closing = ego_speed                  # new object: assume it is standing still
        else:
            raw = (self.prev_gap - gap) / dt
            self.closing += self.alpha * (raw - self.closing)
            # An object sliding sideways into our path makes the gap shrink much faster than
            # anything is really approaching; cap the estimate so it cannot fake a collision.
            self.closing = min(self.closing, ego_speed + cfg.MAX_CLOSING_EXTRA)
        self.prev_gap = gap
        ttc = gap / self.closing if self.closing > 0.1 else float("inf")
        return Obstacle(True, gap, self.closing, max(ego_speed - self.closing, 0.0), ttc)
