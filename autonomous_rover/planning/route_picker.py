"""Choose the destination on a map of the town.

A window shows the road network from above with traffic lights and signs.
Click where the car should go: the A* route is drawn; ENTER starts the drive,
another click changes the destination, ESC lets the car pick a random one.
While the map is open the simulation is paused (synchronous mode).
"""
import math

import numpy as np
import pygame
import carla

import config as cfg

W, H = 960, 720
TOP, BOTTOM, MARGIN = 70, 50, 25

ROAD = (88, 92, 102)
BACKGROUND = (22, 24, 28)
ROUTE = (60, 150, 255)


class RoutePicker:
    def __init__(self, world, amap, planner):
        self.amap, self.planner = amap, planner
        self.lines = [np.array([[w.transform.location.x, w.transform.location.y] for w in p])
                      for p in planner.paths.values() if len(p) > 1]
        pts = np.vstack(self.lines)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        span = np.maximum(hi - lo, 1.0)
        avail_w, avail_h = W - 2 * MARGIN, H - TOP - BOTTOM - 2 * MARGIN
        self.scale = min(avail_w / span[0], avail_h / span[1])
        self.lo = lo
        self.ox = MARGIN + (avail_w - span[0] * self.scale) / 2
        self.oy = TOP + MARGIN + (avail_h - span[1] * self.scale) / 2

        actors = world.get_actors()
        locs = lambda pattern: [(a.get_location().x, a.get_location().y) for a in actors.filter(pattern)]
        self.lights = locs("traffic.traffic_light*")
        self.stops = locs("traffic.stop")
        self.yields = locs("traffic.yield")
        self.background = None

    # CARLA's x points east and y south when seen from above, which matches screen x/y.
    def to_px(self, x, y):
        return int(self.ox + (x - self.lo[0]) * self.scale), int(self.oy + (y - self.lo[1]) * self.scale)

    def to_world(self, px, py):
        return self.lo[0] + (px - self.ox) / self.scale, self.lo[1] + (py - self.oy) / self.scale

    def _render_background(self, small):
        bg = pygame.Surface((W, H))
        bg.fill(BACKGROUND)
        width = max(2, int(3.2 * self.scale))               # roughly one lane wide
        for line in self.lines:
            pygame.draw.lines(bg, ROAD, False, [self.to_px(x, y) for x, y in line], width)
        for x, y in self.lights:
            pygame.draw.circle(bg, (255, 240, 170), self.to_px(x, y), 3)
        for x, y in self.stops:
            px, py = self.to_px(x, y)
            pygame.draw.circle(bg, (220, 30, 30), (px, py), 6)
            bg.blit(small.render("S", True, (255, 255, 255)), (px - 4, py - 8))
        for x, y in self.yields:
            px, py = self.to_px(x, y)
            pygame.draw.polygon(bg, (255, 110, 0), [(px - 6, py - 5), (px + 6, py - 5), (px, py + 6)])
        legend = [((255, 240, 170), "traffic light"), ((220, 30, 30), "stop sign"),
                  ((255, 110, 0), "yield sign"), (ROUTE, "planned route"), ((40, 220, 90), "destination")]
        x = MARGIN
        for colour, text in legend:
            pygame.draw.circle(bg, colour, (x + 6, H - 24), 6)
            bg.blit(small.render(text, True, (220, 220, 220)), (x + 16, H - 33))
            x += 30 + small.size(text)[0]
        return bg

    def _best_route(self, start, wp):
        """Shortest legal route to the clicked spot, trying every driving lane there
        (a click often lands on the lane of the other direction)."""
        lanes, seen = [], set()
        todo = [wp]
        while todo and len(lanes) < 8:
            w = todo.pop()
            key = (w.road_id, w.section_id, w.lane_id)
            if key in seen or w.lane_type != carla.LaneType.Driving:
                continue
            seen.add(key)
            lanes.append(w)
            for other in (w.get_left_lane(), w.get_right_lane()):
                if other is not None:
                    todo.append(other)
        best = None
        for w in lanes:
            path = self.planner.trace_route(start, w.transform.location)
            if path and len(path) >= 10 and (best is None or len(path) < len(best)):
                best = path
        if best is None:
            print(f"[route picker] no route from {self.planner.describe(start)} to lanes "
                  f"{[(w.road_id, w.lane_id) for w in lanes]}", flush=True)
        return best

    def pick(self, car_transform, town_name=""):
        """Waypoint list from the car to the clicked destination, or None (ESC = random)."""
        screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("Choose the destination")
        font = pygame.font.SysFont("consolas", 20)
        small = pygame.font.SysFont("consolas", 16)
        if self.background is None:
            self.background = self._render_background(small)
        clock = pygame.time.Clock()
        start = car_transform.location
        route, goal = None, None
        message = "Click on a road where the car should drive to."

        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return None
                if event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    if route:
                        return route
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    x, y = self.to_world(*event.pos)
                    wp = self.amap.get_waypoint(carla.Location(x=x, y=y, z=0.0), project_to_road=True,
                                                lane_type=carla.LaneType.Driving)
                    if wp is None or wp.transform.location.distance(carla.Location(x=x, y=y, z=wp.transform.location.z)) > 15:
                        message = "That is not on a road - click closer to a road."
                        continue
                    path = self._best_route(start, wp)
                    if not path or len(path) < 10:
                        route, goal = None, None
                        message = "No legal route to that spot (one-way lane?). Try a point nearby."
                        continue
                    route, goal = path, wp.transform.location
                    message = (f"Route: {len(path) * cfg.ROUTE_RES:.0f} m.  ENTER = drive,  "
                               f"click = change destination")

            screen.blit(self.background, (0, 0))
            if route:
                pygame.draw.lines(screen, ROUTE, False,
                                  [self.to_px(w.transform.location.x, w.transform.location.y) for w in route], 4)
            if goal is not None:
                gx, gy = self.to_px(goal.x, goal.y)
                pygame.draw.circle(screen, (40, 220, 90), (gx, gy), 9)
                pygame.draw.circle(screen, (255, 255, 255), (gx, gy), 9, 2)
            # our car: arrow pointing in its driving direction
            cx, cy = self.to_px(start.x, start.y)
            yaw = math.radians(car_transform.rotation.yaw)
            f, r = (math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))
            tip = (cx + 14 * f[0], cy + 14 * f[1])
            pygame.draw.polygon(screen, (255, 255, 255), [tip, (cx - 8 * f[0] + 7 * r[0], cy - 8 * f[1] + 7 * r[1]),
                                                          (cx - 8 * f[0] - 7 * r[0], cy - 8 * f[1] - 7 * r[1])])
            screen.blit(font.render(f"Choose the destination  {town_name}", True, (255, 255, 255)), (MARGIN, 14))
            screen.blit(small.render("white arrow = our car    ESC = random destination", True, (190, 190, 190)),
                        (MARGIN, 42))
            screen.blit(small.render(message, True, (255, 230, 120)), (MARGIN, H - BOTTOM - 4))
            pygame.display.flip()
            clock.tick(30)
