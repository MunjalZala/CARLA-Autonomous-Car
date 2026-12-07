"""Navigation map for the right-hand panel, in the style of a phone sat-nav.

* map turns with the car (heading up), car shown as a blue arrow
* remaining route in blue, destination as a red pin
* banner with the next manoeuvre ("Turn right - 120 m"), found from the route geometry
* bottom bar with remaining distance and time, plus the current speed limit

The town is drawn once onto a large surface; every frame a square around the car
is cut out, the route is drawn on it and it is rotated so the car points up.
"""
import math

import numpy as np
import pygame

import config as cfg

SCALE = 3.0                    # pixels per metre on the map
MARGIN = 420                   # empty border around the town so cut-outs never leave the surface
CROP = 640                     # side of the square cut out around the car (covers the panel when rotated)

LAND = (229, 232, 236)
ROAD = (255, 255, 255)
ROAD_EDGE = (178, 184, 192)
ROUTE = (26, 115, 232)
ROUTE_EDGE = (16, 82, 180)
ROUTE_DONE = (170, 190, 220)
BANNER = (13, 101, 63)
PIN = (234, 67, 53)


def turn_direction(yaw_before, yaw_after, threshold=30.0):
    """'left', 'right' or 'straight' from the heading before and after a junction (degrees).
    CARLA's yaw grows clockwise when seen from above, so a negative change is a left turn."""
    d = (yaw_after - yaw_before + 180.0) % 360.0 - 180.0
    if d < -threshold:
        return "left"
    if d > threshold:
        return "right"
    return "straight"


def next_manoeuvre(in_junction, yaw, idx, res=cfg.ROUTE_RES):
    """(kind, distance) of the next turn along the route.

    in_junction: list of bools per route point, yaw: list of headings per route point.
    kind is 'left', 'right' or 'arrive'. Junctions passed straight through are skipped.
    """
    n = len(yaw)
    j = idx
    while j < n and in_junction[j]:          # already in a junction: look beyond it
        j += 1
    while j < n:
        while j < n and not in_junction[j]:
            j += 1
        if j >= n:
            break
        k = j
        while k < n and in_junction[k]:
            k += 1
        kind = turn_direction(yaw[max(j - 2, 0)], yaw[min(k + 2, n - 1)])
        if kind != "straight":
            return kind, (j - idx) * res
        j = k
    return "arrive", (n - 1 - idx) * res


class NavMap:
    def __init__(self, planner, world, size=(360, 360)):
        self.planner, self.world = planner, world
        self.w, self.h = size
        self.car_px = (self.w // 2, int(self.h * 0.70))      # car sits low, more road ahead
        self.base = None
        self.route_key = None
        self.font = self.big = self.small = None

    # -- static map ----------------------------------------------------------
    def _build(self):
        lanes = [(np.array([[w.transform.location.x, w.transform.location.y] for w in p]),
                  p[0].lane_width) for p in self.planner.paths.values() if len(p) > 1]
        pts = np.vstack([l for l, _ in lanes])
        self.lo = pts.min(axis=0)
        size = ((pts.max(axis=0) - self.lo) * SCALE + 2 * MARGIN).astype(int)
        base = pygame.Surface((int(size[0]), int(size[1])))
        base.fill(LAND)
        for line, width in lanes:                      # outer edge first, then the white road
            pygame.draw.lines(base, ROAD_EDGE, False, [self.px(x, y) for x, y in line],
                              int(width * SCALE) + 4)
        for line, width in lanes:
            pygame.draw.lines(base, ROAD, False, [self.px(x, y) for x, y in line], int(width * SCALE) + 2)
        actors = self.world.get_actors()
        for a in actors.filter("traffic.traffic_light*"):
            loc = a.get_location()
            pygame.draw.circle(base, (60, 60, 60), self.px(loc.x, loc.y), 4)
            pygame.draw.circle(base, (250, 200, 40), self.px(loc.x, loc.y), 2)
        for a in actors.filter("traffic.stop"):
            loc = a.get_location()
            pygame.draw.circle(base, (200, 30, 30), self.px(loc.x, loc.y), 5)
        self.base = base
        self.font = pygame.font.SysFont("segoeui,arial", 22, bold=True)
        self.big = pygame.font.SysFont("segoeui,arial", 26, bold=True)
        self.small = pygame.font.SysFont("segoeui,arial", 16)

    def px(self, x, y):
        """World metres -> pixel on the big map (CARLA x = east = right, y = south = down)."""
        return (int((x - self.lo[0]) * SCALE) + MARGIN, int((y - self.lo[1]) * SCALE) + MARGIN)

    def _route_cache(self, route):
        if self.route_key != id(route):
            self.route_key = id(route)
            self.route_px = np.array([self.px(x, y) for x, y in route.xyz[:, :2]])
            self.yaw = [w.transform.rotation.yaw for w in route.wps]
            self.in_junction = [w.is_junction for w in route.wps]

    # -- every frame ---------------------------------------------------------
    def render(self, route, car_tf, speed, limit):
        if self.base is None:
            self._build()
        self._route_cache(route)
        cx, cy = self.px(car_tf.location.x, car_tf.location.y)
        left, top = cx - CROP // 2, cy - CROP // 2

        crop = pygame.Surface((CROP, CROP))
        crop.fill(LAND)
        crop.blit(self.base, (-left, -top))
        pts = self.route_px - (left, top)
        i = route.idx
        if i > 0:
            pygame.draw.lines(crop, ROUTE_DONE, False, pts[:i + 1].tolist(), 7)
        if len(pts) - i > 1:
            pygame.draw.lines(crop, ROUTE_EDGE, False, pts[i:].tolist(), 11)
            pygame.draw.lines(crop, ROUTE, False, pts[i:].tolist(), 7)
        gx, gy = pts[-1]                                  # destination pin
        pygame.draw.circle(crop, PIN, (int(gx), int(gy)), 9)
        pygame.draw.circle(crop, (255, 255, 255), (int(gx), int(gy)), 9, 2)
        pygame.draw.circle(crop, (120, 20, 15), (int(gx), int(gy)), 3)

        rotated = pygame.transform.rotozoom(crop, car_tf.rotation.yaw + 90.0, 1.0)   # heading up
        panel = pygame.Surface((self.w, self.h))
        panel.fill(LAND)
        # the car's map position is at the centre of the cut-out, and stays there after rotation
        panel.blit(rotated, rotated.get_rect(center=self.car_px))

        self._draw_car(panel)
        self._draw_banner(panel, route)
        self._draw_bottom(panel, route, limit)
        return panel

    def _draw_car(self, panel):
        x, y = self.car_px
        shape = [(x, y - 15), (x + 11, y + 11), (x, y + 5), (x - 11, y + 11)]
        pygame.draw.circle(panel, (26, 115, 232, 60), (x, y), 20, 1)
        pygame.draw.polygon(panel, (255, 255, 255), [(x, y - 19), (x + 14, y + 14), (x, y + 8), (x - 14, y + 14)])
        pygame.draw.polygon(panel, ROUTE, shape)

    def _arrow(self, panel, kind, x, y):
        white = (255, 255, 255)
        if kind == "arrive":
            pygame.draw.circle(panel, white, (x, y - 4), 9)
            pygame.draw.polygon(panel, white, [(x - 7, y), (x + 7, y), (x, y + 13)])
            pygame.draw.circle(panel, BANNER, (x, y - 4), 3)
            return
        if kind == "straight":
            pygame.draw.line(panel, white, (x, y + 14), (x, y - 4), 6)
            pygame.draw.polygon(panel, white, [(x - 10, y - 2), (x + 10, y - 2), (x, y - 15)])
            return
        s = -1 if kind == "left" else 1
        pygame.draw.line(panel, white, (x - 4 * s, y + 15), (x - 4 * s, y - 2), 6)
        pygame.draw.line(panel, white, (x - 4 * s, y - 2), (x + 8 * s, y - 2), 6)
        pygame.draw.polygon(panel, white, [(x + 6 * s, y - 12), (x + 6 * s, y + 8), (x + 17 * s, y - 2)])

    def _draw_banner(self, panel, route):
        kind, dist = next_manoeuvre(self.in_junction, self.yaw, route.idx)
        text = {"left": "Turn left", "right": "Turn right", "arrive": "Destination"}[kind]
        if kind == "arrive" and dist > 60:
            text = "Continue to destination"
        if kind != "arrive" and dist < 8:
            text, dist_txt = text + " now", ""
        else:
            dist_txt = f"{dist:.0f} m" if dist < 1000 else f"{dist / 1000:.1f} km"
        pygame.draw.rect(panel, BANNER, (6, 6, self.w - 12, 58), border_radius=10)
        self._arrow(panel, kind, 34, 35)
        panel.blit(self.big.render(dist_txt or text, True, (255, 255, 255)), (62, 9))
        if dist_txt:
            panel.blit(self.small.render(text, True, (220, 240, 228)), (63, 39))

    def _draw_bottom(self, panel, route, limit):
        remaining = route.remaining()
        minutes = max(1, round(remaining / cfg.NAV_AVG_SPEED / 60.0))
        dist = f"{remaining:.0f} m" if remaining < 1000 else f"{remaining / 1000:.1f} km"
        pygame.draw.rect(panel, (255, 255, 255), (0, self.h - 46, self.w, 46))
        pygame.draw.line(panel, (218, 220, 224), (0, self.h - 46), (self.w, self.h - 46), 1)
        panel.blit(self.font.render(f"{minutes} min", True, (24, 128, 56)), (72, self.h - 40))
        panel.blit(self.small.render(f"{dist}  remaining", True, (95, 99, 104)),
                   (80 + self.font.size(f"{minutes} min")[0], self.h - 33))
        # speed-limit badge
        bx, by = 34, self.h - 23
        pygame.draw.circle(panel, (255, 255, 255), (bx, by), 19)
        pygame.draw.circle(panel, (210, 30, 30), (bx, by), 19, 4)
        label = self.small.render(f"{3.6 * limit:.0f}", True, (20, 20, 20))
        panel.blit(label, label.get_rect(center=(bx, by)))
