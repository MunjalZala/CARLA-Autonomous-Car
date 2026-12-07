"""Behaviour planner: decides how fast to go and whether to steer around something.

States: LANE_KEEP -> FOLLOW (slower traffic ahead) -> STOP_LIGHT (red/yellow)
        -> STOP_SIGN / YIELD / CROSSWALK (signs and road markings)
        -> AVOID (drive around a blocked lane) -> ARRIVED.
"""
import math

import config as cfg
from interfaces import Obstacle, Plan


class Behaviour:
    def __init__(self):
        self.target_offset = 0.0
        self.blocked_time = 0.0
        self.clear_time = 0.0

    def reset(self):
        self.__init__()

    def update(self, speed, obstacle: Obstacle, red_light, route_speed, dist_to_goal,
               find_free_offset, can_return, dt=cfg.DT, red_speed=0.0,
               rule_speed=float("inf"), rule_state=None) -> Plan:
        """
        find_free_offset(): lateral offset of a free neighbouring lane, or None.
        can_return():       True when our own lane is free again.
        """
        target = route_speed
        state = "LANE_KEEP"

        # slow down for the destination
        target = min(target, math.sqrt(2 * 1.5 * max(dist_to_goal - 2.0, 0.0)))
        if dist_to_goal < 3.0:
            return Plan(0.0, self.target_offset, "ARRIVED")

        # keep a time gap to whatever is ahead (adaptive cruise control)
        if obstacle.found:
            wanted_gap = cfg.STOP_GAP + cfg.TIME_GAP * obstacle.lead_speed
            follow = max(0.0, obstacle.lead_speed + 0.6 * (obstacle.gap - wanted_gap))
            if obstacle.gap < cfg.STOP_GAP:
                follow = 0.0
            if follow < target:
                target, state = follow, "FOLLOW"

        if red_light and red_speed <= target:       # red_speed: speed that still stops at the line
            target, state = red_speed, "STOP_LIGHT"

        if rule_state is not None and rule_speed <= target:   # stop / yield / zebra crossing
            target, state = rule_speed, rule_state

        # steer around something that stays in the way
        if self.target_offset == 0.0:
            blocked = (obstacle.found and obstacle.gap < 12.0 and obstacle.lead_speed < 0.5
                       and speed < 0.5 and not red_light and rule_state is None)
            self.blocked_time = self.blocked_time + dt if blocked else 0.0
            if self.blocked_time > cfg.AVOID_WAIT:
                offset = find_free_offset()
                self.blocked_time = 0.0
                if offset is not None:
                    self.target_offset, self.clear_time = offset, 0.0
        else:
            state = "AVOID"
            target = min(target, cfg.AVOID_SPEED)
            self.clear_time = self.clear_time + dt if can_return() else 0.0
            if self.clear_time > 1.0:
                self.target_offset = 0.0

        return Plan(target, self.target_offset, state)
