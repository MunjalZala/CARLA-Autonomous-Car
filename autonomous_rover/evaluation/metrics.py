"""Logging and evaluation metrics."""
import csv
import os
import time

import numpy as np

FIELDS = ["t", "x", "y", "speed", "target_speed", "state", "steer", "throttle", "brake",
          "true_offset", "vision_offset", "vision_conf", "gap", "ttc", "safety"]


class Metrics:
    def __init__(self, log_dir, mode):
        os.makedirs(log_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(log_dir, f"run_{mode}_{stamp}.csv")
        self.summary_path = os.path.join(log_dir, f"summary_{mode}_{stamp}.txt")
        self._file = open(self.csv_path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS)
        self._writer.writeheader()
        self.t = 0.0
        self.distance = 0.0
        self.lane_err = []          # |true offset| while lane keeping
        self.vision_err = []        # |vision offset - true offset|
        self.collisions = []        # (time, other actor)
        self.red_light_violations = 0
        self.routes_started = 0
        self.routes_completed = 0
        self.route_fraction = []

    def step(self, dt, speed, row, in_lane_keeping, vision_valid):
        self.t += dt
        self.distance += speed * dt
        if in_lane_keeping:
            self.lane_err.append(abs(row["true_offset"]))
            if vision_valid:
                self.vision_err.append(abs(row["vision_offset"] - row["true_offset"]))
        row["t"] = round(self.t, 2)
        self._writer.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

    def collision(self, other):
        if not self.collisions or self.t - self.collisions[-1][0] > 2.0:
            self.collisions.append((self.t, other))

    def summary(self, safety_interventions):
        km = self.distance / 1000.0
        lines = [
            f"Driving time              : {self.t:7.1f} s",
            f"Distance driven           : {self.distance:7.1f} m",
            f"Average speed             : {3.6 * self.distance / max(self.t, 1e-6):7.1f} km/h",
            f"Routes completed          : {self.routes_completed} of {self.routes_started}",
        ]
        if self.route_fraction:
            lines.append(f"Mean route completion     : {100 * np.mean(self.route_fraction):7.1f} %")
        lines += [
            f"Collisions                : {len(self.collisions)}"
            + (f"  ({len(self.collisions) / km:.2f} per km)" if km > 0.05 else ""),
            f"Red-light violations      : {self.red_light_violations}",
            f"Emergency-brake events    : {safety_interventions}",
        ]
        if self.lane_err:
            lines.append(f"Mean lane deviation       : {np.mean(self.lane_err):7.2f} m "
                         f"(max {np.max(self.lane_err):.2f} m)")
        if self.vision_err:
            lines.append(f"Lane-detection error      : {np.mean(self.vision_err):7.2f} m "
                         f"(vs. map ground truth, {len(self.vision_err)} frames)")
        for t, other in self.collisions:
            lines.append(f"  collision at {t:.1f} s with {other}")
        return "\n".join(lines)

    def close(self, safety_interventions, extra=""):
        text = self.summary(safety_interventions) + ("\n" + extra if extra else "")
        self._file.close()
        with open(self.summary_path, "w") as f:
            f.write(text + "\n")
        return text
