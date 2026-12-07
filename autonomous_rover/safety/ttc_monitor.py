"""Independent safety layer.

It does not know about routes, traffic lights or the planner's intentions. It
only looks at the gap and time-to-collision on the path being driven, and its
brake command overrides everything else.
"""
import config as cfg
from interfaces import Obstacle, SafetyCommand


class SafetyMonitor:
    def __init__(self):
        self.interventions = 0
        self._active = False

    def check(self, obstacle: Obstacle, speed) -> SafetyCommand:
        cmd = SafetyCommand()
        if obstacle.found:
            if obstacle.gap < cfg.MIN_GAP:
                cmd = SafetyCommand(True, f"gap {obstacle.gap:.1f} m")
            elif obstacle.ttc < cfg.TTC_BRAKE and speed > 0.5:
                cmd = SafetyCommand(True, f"TTC {obstacle.ttc:.1f} s")
        if cmd.brake and not self._active and speed > 0.5:
            self.interventions += 1
        self._active = cmd.brake
        return cmd
