"""Shared data formats between the modules.

Every module only reads and writes these types, so each team member can work
on one module without touching the others.

Vehicle frame used everywhere: x forward, y to the RIGHT, origin at the car.
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class LaneEstimate:                 # perception/lane_detection.py -> control
    valid: bool = False
    offset: float = 0.0             # car position relative to lane centre (m, + = right)
    heading: float = 0.0            # lane direction relative to the car (rad, + = lane turns right)
    confidence: float = 0.0         # 0..1
    coeffs: Tuple[float, ...] = ()  # lane centre y(x) polynomial, highest power first
    x_range: Tuple[float, float] = (0.0, 0.0)

    def centre_at(self, x: float) -> float:
        y = 0.0
        for c in self.coeffs:
            y = y * x + c
        return y


@dataclass
class Obstacle:                     # perception/obstacles.py -> planning + safety
    found: bool = False
    gap: float = float("inf")       # free distance along our path (m)
    closing_speed: float = 0.0      # + = we are getting closer (m/s)
    lead_speed: float = 0.0         # estimated speed of the obstacle (m/s)
    ttc: float = float("inf")       # time to collision (s)


@dataclass
class Plan:                         # planning/behaviour.py -> control
    target_speed: float = 0.0       # m/s
    lateral_offset: float = 0.0     # wanted shift from the route (m, + = right)
    state: str = "LANE_KEEP"        # LANE_KEEP | FOLLOW | STOP_LIGHT | AVOID | ARRIVED


@dataclass
class SafetyCommand:                # safety/ttc_monitor.py -> main loop (always wins)
    brake: bool = False
    reason: str = ""


@dataclass
class Command:                      # control -> CARLA
    steer: float = 0.0              # -1..1 (+ = right)
    throttle: float = 0.0
    brake: float = 0.0
    target_point: Optional[Tuple[float, float]] = field(default=None)
