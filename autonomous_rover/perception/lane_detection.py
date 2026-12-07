"""Lane detection from the front camera.

Input : per-pixel class image (H x W, uint8) from CARLA's semantic-segmentation
        camera. Lane-marking pixels play the role of a lane-segmentation CNN's
        output; swap in your own network by producing the same mask.
Output: LaneEstimate (offset, heading, lane-centre polynomial, confidence).

Method: project marking pixels onto the road plane (flat-ground bird's-eye
view), then follow the left and right line outwards in distance slices
(sliding window) and fit a polynomial through the lane centres.
"""
import math
import numpy as np

import config as cfg
from interfaces import LaneEstimate


class LaneDetector:
    def __init__(self, w=cfg.CAM_W, h=cfg.CAM_H, fov=cfg.CAM_FOV,
                 cam_x=cfg.CAM_X, cam_z=cfg.CAM_Z, tag=cfg.ROADLINE_TAG):
        self.f = w / (2.0 * math.tan(math.radians(fov) / 2.0))
        self.cx, self.cy = w / 2.0, h / 2.0
        self.cam_x, self.cam_z, self.tag = cam_x, cam_z, tag
        self.v0 = int(self.cy) + 8                 # ignore rows near the horizon
        self.width = cfg.LANE_DEFAULT_WIDTH
        self.seed = 0.0                            # lane-centre guess for the nearest slice
        self.debug_points = np.zeros((0, 2))       # (x, y) centres, for drawing

    # -- geometry ----------------------------------------------------------
    def ground_points(self, mask):
        """Marking pixels -> (x forward, y right) on the road plane, in metres."""
        v, u = np.nonzero(mask[self.v0:, :])
        v = v + self.v0
        t = self.cam_z * self.f / (v - self.cy)    # forward distance from the camera
        x = t + self.cam_x
        y = t * (u - self.cx) / self.f
        keep = x <= cfg.LANE_X_MAX
        return x[keep], y[keep]

    def to_pixel(self, x, y):
        """Road-plane point -> image pixel (for drawing overlays)."""
        t = max(x - self.cam_x, 0.1)
        return int(self.cx + self.f * y / t), int(self.cy + self.f * self.cam_z / t)

    # -- detection ---------------------------------------------------------
    def detect(self, tags) -> LaneEstimate:
        x, y = self.ground_points(tags == self.tag)
        centres = []
        c = self.seed
        edges = np.arange(cfg.LANE_X_MIN, cfg.LANE_X_MAX + 1e-6, cfg.LANE_SLICE)
        for x0, x1 in zip(edges[:-1], edges[1:]):
            ys = y[(x >= x0) & (x < x1)]
            if ys.size == 0:
                continue
            d = ys - c
            if np.count_nonzero(np.abs(d) < 0.5) > cfg.LANE_MIN_PTS:
                continue                            # paint in the lane itself: stop line, zebra, arrow
            left = ys[(d > -3.0) & (d < -0.7)]
            right = ys[(d > 0.7) & (d < 3.0)]
            l = float(np.median(left)) if left.size >= cfg.LANE_MIN_PTS else None
            r = float(np.median(right)) if right.size >= cfg.LANE_MIN_PTS else None
            if l is not None and r is not None:
                w = r - l
                if 2.5 < w < 4.5:
                    self.width = 0.9 * self.width + 0.1 * w
                    c = 0.5 * (l + r)
                else:                               # implausible: trust the nearer line
                    c = l + self.width / 2 if abs(l - c) < abs(r - c) else r - self.width / 2
            elif l is not None:
                c = l + self.width / 2
            elif r is not None:
                c = r - self.width / 2
            else:
                continue
            centres.append((0.5 * (x0 + x1), c))

        n_slices = len(edges) - 1
        if len(centres) < 2:
            self.seed *= 0.9                        # lost: drift back to "straight ahead"
            self.debug_points = np.zeros((0, 2))
            return LaneEstimate(valid=False, confidence=len(centres) / n_slices)

        pts = np.array(centres)
        self.debug_points = pts
        deg = 2 if len(centres) >= 4 else 1
        coeffs = np.polyfit(pts[:, 0], pts[:, 1], deg)
        self.seed = 0.7 * self.seed + 0.3 * float(pts[0, 1])
        self.seed = float(np.clip(self.seed, -1.2, 1.2))            # stay on our own lane
        return LaneEstimate(
            valid=True,
            offset=-float(np.polyval(coeffs, 0.0)),                 # lane centre beside the car
            heading=float(math.atan(coeffs[-2])),
            confidence=len(centres) / n_slices,
            coeffs=tuple(float(k) for k in coeffs),
            x_range=(float(pts[0, 0]), float(pts[-1, 0])),
        )
