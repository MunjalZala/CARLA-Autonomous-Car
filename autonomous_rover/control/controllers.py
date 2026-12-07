"""Vehicle control: PID for speed, Pure Pursuit for steering."""
import math

import numpy as np

import config as cfg


class SpeedPID:
    def __init__(self, kp=cfg.PID_KP, ki=cfg.PID_KI):
        self.kp, self.ki, self.integral = kp, ki, 0.0

    def reset(self):
        self.integral = 0.0

    def step(self, target, speed, dt=cfg.DT):
        """Returns (throttle, brake)."""
        if target < 0.1:
            self.integral = 0.0
            return 0.0, (0.7 if speed < 1.0 else 0.5)      # stop and hold
        err = target - speed
        self.integral = float(np.clip(self.integral + err * dt, -5.0, 5.0))
        u = self.kp * err + self.ki * self.integral
        if u >= 0:
            return min(u, cfg.MAX_THROTTLE), 0.0
        return 0.0, min(-u * 0.6, 1.0)


def lookahead_distance(speed):
    return float(np.clip(cfg.LOOKAHEAD_MIN + cfg.LOOKAHEAD_GAIN * speed,
                         cfg.LOOKAHEAD_MIN, cfg.LOOKAHEAD_MAX))


def lookahead_point(path, distance):
    """First path point (vehicle frame) in front of the car at least `distance` away."""
    d = np.linalg.norm(path, axis=1)
    ok = np.nonzero((d >= distance) & (path[:, 0] > 0.0))[0]
    i = ok[0] if ok.size else len(path) - 1
    return float(path[i, 0]), float(path[i, 1])


def pure_pursuit(target, max_steer_rad, wheelbase=cfg.WHEELBASE):
    """Steering command (-1..1, + = right) that drives an arc through `target` (x fwd, y right)."""
    x, y = target
    l2 = x * x + y * y
    if l2 < 1e-6:
        return 0.0
    curvature = 2.0 * y / l2
    return float(np.clip(math.atan(wheelbase * curvature) / max_steer_rad, -1.0, 1.0))
