"""Timeline of what the car decided, for the console and the results summary.

Behaviour states can flicker for a frame or two (e.g. FOLLOW <-> LANE_KEEP in
traffic), so a new state is only reported once it has lasted HOLD_FRAMES.
Emergency braking is reported immediately.
"""
from collections import Counter

HOLD_FRAMES = 10                  # 0.5 s at 20 FPS

# what each state means, printed next to the transition
EXPLAIN = {
    "LANE_KEEP": "lane keeping (camera + route)",
    "FOLLOW": "slower traffic / obstacle ahead, keeping distance",
    "STOP_LIGHT": "red light ahead, stopping at the line",
    "STOP_SIGN": "STOP sign ahead, full stop at the line",
    "YIELD": "yield sign, giving way to traffic",
    "CROSSWALK": "pedestrian on the zebra crossing, stopping",
    "AVOID": "lane blocked, driving around it",
    "ARRIVED": "destination reached",
    "EMERGENCY BRAKE": "safety layer: collision imminent",
}


class EventLog:
    def __init__(self, printer=print):
        self.printer = printer
        self.reported = None
        self.candidate = None
        self.count = 0
        self.entered = Counter()       # how often each state was entered
        self.notes = []                # (time, text) of scenario events

    def update(self, t, state):
        if state == self.reported:
            self.candidate, self.count = None, 0
            return
        if state != self.candidate:
            self.candidate, self.count = state, 0
        self.count += 1
        if self.count >= HOLD_FRAMES or state == "EMERGENCY BRAKE":
            if self.reported is not None or state != "LANE_KEEP":
                self.printer(f"[{t:6.1f} s] {self.reported or 'START'} -> {state}: {EXPLAIN.get(state, '')}")
            self.reported = state
            self.entered[state] += 1
            self.candidate, self.count = None, 0

    def note(self, t, text):
        self.notes.append((t, text))
        self.printer(f"[{t:6.1f} s] EVENT {text}")

    def summary(self):
        lines = ["Behaviour states entered  : " + ", ".join(
            f"{s} x{n}" for s, n in sorted(self.entered.items())) if self.entered else
            "Behaviour states entered  : -"]
        for t, text in self.notes:
            lines.append(f"  {t:6.1f} s  {text}")
        return "\n".join(lines)
