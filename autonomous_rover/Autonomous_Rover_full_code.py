"""
Autonomous Rover - complete source code (all modules in one file)
CARLA 0.9.15 self-driving car: lane following, A* navigation, traffic rules,
obstacle avoidance and an independent emergency brake.

This file is for reading and submission. To RUN the project use the folder
version (scripts/run_full_demo.bat), because the modules import each other
by package name.

Contents:
  - main.py
  - config.py
  - interfaces.py
  - control/__init__.py
  - control/controllers.py
  - evaluation/__init__.py
  - evaluation/car_icon.py
  - evaluation/events.py
  - evaluation/metrics.py
  - perception/__init__.py
  - perception/lane_detection.py
  - perception/obstacles.py
  - planning/__init__.py
  - planning/behaviour.py
  - planning/global_planner.py
  - planning/local_planner.py
  - planning/route_picker.py
  - planning/rule_map.py
  - planning/traffic_lights.py
  - planning/traffic_rules.py
  - safety/__init__.py
  - safety/ttc_monitor.py
  - scenarios/__init__.py
  - scenarios/full_demo.py
  - scenarios/world_setup.py
  - tests/test_offline.py
  - tools/map_probe.py
  - ui/__init__.py
  - ui/nav_map.py
"""


###############################################################################
# FILE: main.py
###############################################################################

"""Autonomous car in CARLA: lane following, navigation, obstacle and collision avoidance.

Start CARLA first, then:
    python main.py --mode nav      # drive to random destinations through traffic
    python main.py --mode lane     # follow the lane from the camera, no destination
    python main.py --scenario parked   # a parked car blocks the lane: drive around it
    python main.py --scenario full     # everything in one drive: traffic, pedestrians,
                                       # parked car, red lights, signs, a pedestrian crossing
    python main.py --scenario signs    # routes chosen to pass stop / yield signs and zebra crossings

    python main.py --pick              # choose the destination on a map of the city
    python main.py --goal -50,30       # drive to these map coordinates (x,y in metres)

Keys in the window:  M = choose a new destination on the map,  N = random new destination,
                     V = swap chase view / front camera,  L = navigation map / LiDAR view,
                     ESC = quit (prints the results).
"""
import argparse
import faulthandler
import math
import os
import random
import subprocess
import sys

import numpy as np
import pygame
import carla

import config as cfg
from interfaces import Command
from perception.lane_detection import LaneDetector
from perception.obstacles import ObstacleTracker, filter_lidar, path_gap, shift_path
from planning.global_planner import GlobalPlanner, curve_speed_profile
from planning.behaviour import Behaviour
from planning import local_planner, traffic_lights, rule_map
from planning.traffic_rules import RuleTracker, new_stats
from planning.route_picker import RoutePicker
from control.controllers import SpeedPID, lookahead_distance, lookahead_point, pure_pursuit
from safety.ttc_monitor import SafetyMonitor
from evaluation.metrics import Metrics
from evaluation.events import EventLog
from evaluation.car_icon import make_car_sprite
from ui.nav_map import NavMap
from scenarios import world_setup, full_demo

faulthandler.enable()

LOAD_TOWN = """
import sys, carla
client = carla.Client(sys.argv[1], int(sys.argv[2]))
client.set_timeout(180.0)
world = client.load_world(sys.argv[3])
settings = world.get_settings()
settings.synchronous_mode = False
world.apply_settings(settings)
for _ in range(10):
    world.wait_for_tick(30.0)
print("Loaded", world.get_map().name, flush=True)
"""

BEV = cfg.CAM_H            # size of the top-down LiDAR view (pixels)
HUD_H = 82
BEV_SCALE = 8.5            # pixels per metre


class Route:
    def __init__(self, waypoints, world, amap):
        self.wps = waypoints
        self.xyz = np.array([[w.transform.location.x, w.transform.location.y,
                              w.transform.location.z] for w in waypoints])
        self.speed = curve_speed_profile(self.xyz[:, :2])
        self.stops = traffic_lights.find_stops(world, waypoints, self.xyz)
        self.rules = rule_map.find_rules(world, amap, waypoints, self.xyz)   # signs + markings
        self.tracker = None
        self.idx = 0

    def describe(self):
        kinds = [r.kind for r in self.rules]
        return (f"{len(self.stops)} traffic lights, {kinds.count('stop')} stop, "
                f"{kinds.count('yield')} yield, {kinds.count('speed')} speed-limit signs, "
                f"{kinds.count('crosswalk')} zebra crossings")

    def advance(self, pos_xy):
        window = self.xyz[self.idx:self.idx + 40, :2]
        self.idx += int(np.argmin(np.linalg.norm(window - pos_xy, axis=1)))

    def remaining(self):
        return (len(self.wps) - 1 - self.idx) * cfg.ROUTE_RES

    def fraction(self):
        return self.idx / max(len(self.wps) - 1, 1)

    def path_in_vehicle_frame(self, inv):
        pts = self.xyz[self.idx:self.idx + 70]
        hom = np.hstack([pts, np.ones((len(pts), 1))])
        return (hom @ inv.T)[:, :2]

    def speed_ahead(self):
        return float(self.speed[self.idx:self.idx + 15].min())


def lateral_offset(car_loc, wp):
    """Signed distance of the car from a waypoint's lane centre (+ = right)."""
    right = wp.transform.get_right_vector()
    loc = wp.transform.location
    return (car_loc.x - loc.x) * right.x + (car_loc.y - loc.y) * right.y


def choose_target(mode, path, speed, lane, offset, state):
    """Steering target point: route, camera lane, or both (vehicle frame)."""
    dist = lookahead_distance(speed)
    target = lookahead_point(path, dist)
    used_vision = False
    if (lane.valid and lane.confidence >= cfg.LANE_MIN_CONF
            and abs(offset) < 0.05 and state != "AVOID"):
        x = float(np.clip(dist, lane.x_range[0], lane.x_range[1]))
        y = lane.centre_at(x)
        ref = lookahead_point(path, x)
        if mode == "lane" and abs(y - ref[1]) < 1.5:
            target, used_vision = (x, y), True            # camera only
        elif mode == "nav" and abs(y - ref[1]) < cfg.LANE_PATH_GATE:
            target, used_vision = (x, 0.5 * (y + ref[1])), True   # camera corrects the route
    return target, used_vision


MARK_COLOURS = {"stop": (255, 40, 40), "yield": (255, 170, 0), "crosswalk": (255, 255, 255),
                "speed": (90, 170, 255)}


PIP_SCALE = 0.42           # size of the small picture-in-picture view


def draw(screen, font, rgb, detector, lane, used_vision, target, points, path, hud, marks=(),
         car_sprite=None, car_offset=(0.0, 0.0), chase=None, chase_big=True, right_panel=None):
    screen.fill((20, 20, 20))
    front = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))      # front camera + detected lane
    if lane.valid:
        xs = np.linspace(lane.x_range[0], lane.x_range[1], 12)
        pix = [detector.to_pixel(x, lane.centre_at(x)) for x in xs]
        pygame.draw.lines(front, (0, 255, 0) if used_vision else (255, 220, 0), False, pix, 3)
    if chase is None:
        screen.blit(front, (0, 0))
    else:
        chase_surf = pygame.surfarray.make_surface(chase.swapaxes(0, 1))
        big, small = (chase_surf, front) if chase_big else (front, chase_surf)
        screen.blit(big, (0, 0))
        w, h = int(cfg.CAM_W * PIP_SCALE), int(cfg.CAM_H * PIP_SCALE)
        pip = pygame.transform.smoothscale(small, (w, h))
        x0, y0 = cfg.CAM_W - w - 10, 10
        pygame.draw.rect(screen, (230, 230, 230), (x0 - 2, y0 - 2, w + 4, h + 4))
        screen.blit(pip, (x0, y0))
        label = "front camera: lane detection" if chase_big else "chase camera"
        screen.blit(font.render(label, True, (255, 255, 255), (0, 0, 0)), (x0, y0 + h + 4))

    view = np.full((BEV, BEV, 3), 34, dtype=np.uint8)
    cx, cy = BEV // 2, int(BEV * 0.78)
    if len(points):
        px = (cx + points[:, 1] * BEV_SCALE).astype(int)
        py = (cy - points[:, 0] * BEV_SCALE).astype(int)
        ok = (px >= 0) & (px < BEV) & (py >= 0) & (py < BEV)
        view[py[ok], px[ok]] = (0, 255, 120)
    surf = pygame.surfarray.make_surface(view.swapaxes(0, 1))
    if len(path) > 1:
        pts = [(cx + p[1] * BEV_SCALE, cy - p[0] * BEV_SCALE) for p in path]
        pygame.draw.lines(surf, (80, 160, 255), False, pts, 2)
    if car_sprite is not None:                           # our car, drawn to its real size
        ox, oy = car_offset
        surf.blit(car_sprite, car_sprite.get_rect(center=(cx + oy * BEV_SCALE, cy - ox * BEV_SCALE)))
    else:
        pygame.draw.rect(surf, (255, 60, 60), (cx - 4, cy - 10, 8, 20))
    for kind, label, x, y in marks:                     # signs / markings ahead on the route
        px, py = cx + y * BEV_SCALE, cy - x * BEV_SCALE
        if 0 <= px < BEV and 0 <= py < BEV:
            colour = MARK_COLOURS[kind]
            pygame.draw.line(surf, colour, (px - 9, py), (px + 9, py), 4)
            surf.blit(font.render(label, True, colour), (px + 12, py - 9))
    screen.blit(right_panel if right_panel is not None else surf, (cfg.CAM_W, 0))

    for i, line in enumerate(hud):
        screen.blit(font.render(line, True, (255, 255, 255)), (10, cfg.CAM_H + 6 + 24 * i))
    pygame.display.flip()


def run(args):
    random.seed(args.seed)
    client = carla.Client(cfg.HOST, cfg.PORT)
    client.set_timeout(60.0)
    world = client.get_world()
    if args.town and not world.get_map().name.endswith(args.town):
        # Load the town in a separate short-lived process: changing the town inside this
        # client makes CARLA 0.9.15 crash when the Traffic Manager is created afterwards.
        print("Loading", args.town, "...", flush=True)
        subprocess.run([sys.executable, "-c", LOAD_TOWN, cfg.HOST, str(cfg.PORT), args.town],
                       check=True)
        client = carla.Client(cfg.HOST, cfg.PORT)
        client.set_timeout(60.0)
        world = client.get_world()
    # Advance the world a few frames before using it: a freshly loaded town, or a server
    # left in synchronous mode by a crashed earlier run, has no frame for us yet.
    for _ in range(5):
        if world.get_settings().synchronous_mode:
            world.tick(30.0)
        else:
            world.wait_for_tick(30.0)
    amap = world.get_map()
    print("Connected. Map:", amap.name, flush=True)

    original = world.get_settings()
    original.synchronous_mode = False        # always hand the server back in normal mode
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = cfg.DT
    world.apply_settings(settings)
    # Own Traffic Manager port per run: a Traffic Manager left behind by a crashed earlier run
    # stays registered on the server and would crash this client if we reused its port.
    tm_port = cfg.TM_PORT + os.getpid() % 1000
    tm = client.get_trafficmanager(tm_port)
    tm.set_synchronous_mode(True)
    tm.set_global_distance_to_leading_vehicle(2.5)
    tm.global_percentage_speed_difference(30.0)
    tm.set_random_device_seed(args.seed)

    world_setup.clean_world(client, world)
    world.tick()

    car = sensors = None
    traffic = ([], [], [])
    extra = []
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    metrics = Metrics(log_dir, args.scenario or args.mode)
    safety = SafetyMonitor()
    events = EventLog(lambda text: print(text, flush=True))
    rule_stats = new_stats()
    speed_limit = cfg.DEFAULT_LIMIT
    pedestrian = None
    route = None
    try:
        print("Building the road graph ...", flush=True)
        planner = GlobalPlanner(amap)
        print(f"Road graph: {len(planner.pos)} nodes, {len(planner.paths)} lane segments", flush=True)

        parked = args.scenario == "parked"
        full = args.scenario == "full"
        car = world_setup.spawn_ego(world, world_setup.pick_spawn(world, need_side_lane=parked or full))
        world.tick()
        if full:
            obstacle_car = full_demo.setup_parked_car(world, amap, car, events)
            if obstacle_car:
                extra.append(obstacle_car)
            pedestrian = full_demo.PedestrianCrossing(world, events)
        if parked:
            obstacle_car = world_setup.spawn_parked_car(world, amap.get_waypoint(car.get_location()))
            if obstacle_car:
                extra.append(obstacle_car)
                print("Parked car placed in our lane 45 m ahead", flush=True)
        print("Road network reachable from the car:", planner.describe(car.get_location()), flush=True)
        sensors = world_setup.Sensors(world, car)
        print("Sensors attached", flush=True)
        traffic = world_setup.spawn_traffic(client, world, tm, args.traffic, args.walkers,
                                            car.get_location(),
                                            cross_factor=0.5 if args.scenario == "signs" else 0.1)
        physics = car.get_physics_control()
        max_steer = math.radians(physics.wheels[0].max_steer_angle)
        front, rear = physics.wheels[0].position, physics.wheels[2].position   # centimetres
        wheelbase = math.dist((front.x, front.y), (rear.x, rear.y)) / 100.0
        if not 2.0 < wheelbase < 4.0:
            wheelbase = cfg.WHEELBASE
        bb = car.bounding_box

        detector, tracker = LaneDetector(), ObstacleTracker()
        behaviour, pid = Behaviour(), SpeedPID()

        watcher = rule_map.TrafficWatcher(world, amap, ignore_ids={car.id})
        prefer_signs = args.scenario in ("signs", "full")

        ui = {"picker": None, "goal": args.goal, "window_reset": False}

        def route_to_goal(loc):
            """--goal x,y: route to the road nearest these coordinates (used once, at the start)."""
            try:
                gx, gy = (float(v) for v in ui["goal"].split(","))
            except ValueError:
                print(f"--goal must look like  -50,30  (got {ui['goal']!r})", flush=True)
                return None
            finally:
                ui["goal"] = None
            wp = amap.get_waypoint(carla.Location(x=gx, y=gy, z=0.0), project_to_road=True,
                                   lane_type=carla.LaneType.Driving)
            wps = planner.trace_route(loc, wp.transform.location) if wp else None
            if not wps:
                print(f"No legal route to ({gx:.0f}, {gy:.0f}); choosing another destination", flush=True)
                return None
            return Route(wps, world, amap)

        def route_from_map():
            if ui["picker"] is None:
                ui["picker"] = RoutePicker(world, amap, planner)
            pygame.init()
            wps = ui["picker"].pick(car.get_transform(), amap.name.split("/")[-1])
            ui["window_reset"] = True              # the driving window has to be reopened
            return Route(wps, world, amap) if wps else None

        def new_route(force_pick=False):
            loc = car.get_location()
            r = None
            if ui["goal"]:
                r = route_to_goal(loc)
            if r is None and args.mode == "nav" and (args.pick or force_pick):
                r = route_from_map()
            if r is None and args.mode == "nav":
                for _ in range(12 if prefer_signs else 1):   # pick the route with most signs
                    wps = planner.random_route(loc)
                    if wps is None:
                        continue
                    cand = Route(wps, world, amap)
                    if r is None or rule_map.score(cand.rules) > rule_map.score(r.rules):
                        r = cand
                if r is None:
                    print("No route found from here, following the road instead", flush=True)
            if r is None:
                r = Route(planner.lane_walk(loc), world, amap)
            r.tracker = RuleTracker(r.rules, speed_limit, stats=rule_stats)
            metrics.routes_started += 1
            behaviour.reset(), pid.reset(), tracker.reset()
            end = r.wps[-1].transform.location
            print(f"Route {metrics.routes_started}: {len(r.wps) * cfg.ROUTE_RES:.0f} m "
                  f"to ({end.x:.0f}, {end.y:.0f}), {r.describe()}", flush=True)
            return r

        route = new_route()
        ui["window_reset"] = False                 # the driving window is opened below anyway

        print("Warming up sensors ...", flush=True)
        for i in range(5):
            f = world.tick(60.0)
            got = sensors.read(f)
            print(f"  warm-up tick {i + 1}/5:", "ok" if got else "no data", flush=True)

        print("Opening window ...", flush=True)
        pygame.init()
        screen = pygame.display.set_mode((cfg.CAM_W + BEV, cfg.CAM_H + HUD_H))
        pygame.display.set_caption("CARLA autonomous car")
        font = pygame.font.SysFont("consolas", 18)
        car_sprite = make_car_sprite(2 * bb.extent.x * BEV_SCALE, 2 * bb.extent.y * BEV_SCALE)
        chase_big = True
        show_nav = True                              # right panel: navigation map (L = LiDAR view)
        nav = NavMap(planner, world, (BEV, BEV))
        print("Running. ESC in the window = quit, N = new destination", flush=True)

        offset = 0.0                 # lateral shift from the route currently applied
        stuck_time = 0.0
        crossed = set()
        hit_walker = False
        frames_saved = 0
        frame_dir = os.path.join(log_dir, "frames")
        os.makedirs(frame_dir, exist_ok=True)
        video_dir, video_n, frame_no = None, 0, 0
        if args.record:                          # window recorded as JPEGs, for a demo video
            video_dir = os.path.join(log_dir, "video_" + os.path.basename(metrics.csv_path)[4:-4])
            os.makedirs(video_dir, exist_ok=True)
            print(f"Recording {args.record} frames per second to {video_dir}", flush=True)
        spectator = world.get_spectator()

        while True:
            skip_route = pick_now = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    print("Quit requested", flush=True)
                    return
                if event.type == pygame.KEYDOWN and event.key == pygame.K_n:
                    skip_route = True
                if event.type == pygame.KEYDOWN and event.key == pygame.K_v:
                    chase_big = not chase_big
                if event.type == pygame.KEYDOWN and event.key == pygame.K_m and args.mode == "nav":
                    pick_now = True
                if event.type == pygame.KEYDOWN and event.key == pygame.K_l:
                    show_nav = not show_nav

            frame = world.tick(60.0)
            data = sensors.read(frame)
            if data is None:
                print("Warning: sensor data late, skipping frame", flush=True)
                continue

            # ---- state of the car -------------------------------------------------
            tf = car.get_transform()
            vel = car.get_velocity()
            speed = math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
            inv = np.array(tf.get_inverse_matrix())
            route.advance(np.array([tf.location.x, tf.location.y]))
            ref_wp = route.wps[route.idx]

            # ---- perception -------------------------------------------------------
            img = np.frombuffer(data["rgb"].raw_data, dtype=np.uint8).reshape(cfg.CAM_H, cfg.CAM_W, 4)
            rgb = img[:, :, 2::-1]
            chase = np.frombuffer(data["chase"].raw_data, dtype=np.uint8).reshape(
                cfg.CAM_H, cfg.CAM_W, 4)[:, :, 2::-1]
            tags = np.frombuffer(data["seg"].raw_data, dtype=np.uint8).reshape(
                cfg.CAM_H, cfg.CAM_W, 4)[:, :, 2]
            lane = detector.detect(tags)
            raw = np.frombuffer(data["lidar"].raw_data, dtype=np.float32).reshape(-1, 4)
            points = filter_lidar(raw)

            base_path = route.path_in_vehicle_frame(inv)
            path = shift_path(base_path, offset)
            obstacle = tracker.update(path_gap(points, path), speed)

            # ---- traffic signs and road markings ---------------------------------
            watcher.refresh(frame)
            rules = route.tracker.update(
                route.idx, speed,
                lambda r, strict: watcher.junction_busy(r, route.wps, strict),
                watcher.crosswalk_busy)
            speed_limit = route.tracker.limit
            for text in route.tracker.notes:
                events.note(metrics.t, text)
            route.tracker.notes.clear()

            # ---- planning ---------------------------------------------------------
            red, red_speed, light = traffic_lights.red_light_ahead(route.stops, route.idx, speed)
            if not red and car.is_at_traffic_light() and not ref_wp.is_junction:
                here = car.get_traffic_light_state()     # backup: light not matched to the route
                if here in (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow):
                    red, red_speed, light = True, 0.0, here
            plan = behaviour.update(
                speed, obstacle, red, min(route.speed_ahead(), rules.limit), route.remaining(),
                lambda: local_planner.find_free_offset(route.wps, route.idx, points, base_path),
                lambda: local_planner.can_return(points, base_path, offset), red_speed=red_speed,
                rule_speed=rules.cap, rule_state=rules.state)
            step = cfg.OFFSET_RATE * cfg.DT
            offset += float(np.clip(plan.lateral_offset - offset, -step, step))

            # ---- control ----------------------------------------------------------
            target, used_vision = choose_target(args.mode, path, speed, lane, offset, plan.state)
            throttle, brake = pid.step(plan.target_speed, speed)
            cmd = Command(pure_pursuit(target, max_steer, wheelbase), throttle, brake, target)

            # ---- safety (always wins) ---------------------------------------------
            guard = safety.check(obstacle, speed)
            if guard.brake:
                cmd.throttle, cmd.brake = 0.0, 1.0
                pid.reset()
            car.apply_control(carla.VehicleControl(
                throttle=cmd.throttle, steer=cmd.steer, brake=cmd.brake))

            # ---- bookkeeping ------------------------------------------------------
            while not sensors.collisions.empty():
                other = sensors.collisions.get()
                metrics.collision(other)
                hit_walker = hit_walker or other.startswith("walker")
                print(f"COLLISION with {other} at t={metrics.t:.1f}s", flush=True)
            for i, tl in route.stops:                    # crossed a stop line on red?
                if route.idx - 4 <= i < route.idx - 2 and (i, tl.id) not in crossed:
                    crossed.add((i, tl.id))
                    if tl.get_state() == carla.TrafficLightState.Red:
                        metrics.red_light_violations += 1
                        print(f"RED LIGHT crossed at t={metrics.t:.1f}s", flush=True)

            true_offset = lateral_offset(tf.location, ref_wp)
            keeping = plan.state != "AVOID" and abs(offset) < 0.05 and not ref_wp.is_junction
            metrics.step(cfg.DT, speed, {
                "x": tf.location.x, "y": tf.location.y, "speed": speed,
                "target_speed": plan.target_speed, "state": plan.state,
                "steer": cmd.steer, "throttle": cmd.throttle, "brake": cmd.brake,
                "true_offset": true_offset, "vision_offset": lane.offset if lane.valid else 0.0,
                "vision_conf": lane.confidence,
                "gap": obstacle.gap if obstacle.found else -1.0,
                "ttc": min(obstacle.ttc, 99.0), "safety": int(guard.brake)},
                keeping, lane.valid and lane.confidence >= cfg.LANE_MIN_CONF)

            fwd = tf.get_forward_vector()
            spectator.set_transform(carla.Transform(
                tf.location + carla.Location(x=-9 * fwd.x, y=-9 * fwd.y, z=6),
                carla.Rotation(pitch=-22, yaw=tf.rotation.yaw)))

            state = "EMERGENCY BRAKE" if guard.brake else plan.state
            events.update(metrics.t, state)
            if pedestrian is not None:
                pedestrian.maybe_start(metrics.t, metrics.distance, speed, plan.state, offset,
                                       route, cfg.ROUTE_RES)
                pedestrian.update(metrics.t, speed, tf.location, hit_walker)
            gap_txt = f"{obstacle.gap:4.1f} m" if obstacle.found else "  -   "
            marks = []
            for r in route.rules:
                ahead = (r.idx - route.idx) * cfg.ROUTE_RES
                if -5.0 < ahead < 60.0:
                    v = inv @ np.array([r.xyz[0], r.xyz[1], r.xyz[2], 1.0])
                    marks.append((r.kind, r.label(), float(v[0]), float(v[1])))
            draw(screen, font, rgb, detector, lane, used_vision, target, points, path, [
                f"{state:<15} {3.6 * speed:4.1f} km/h (target {3.6 * plan.target_speed:4.1f}, "
                f"limit {3.6 * min(speed_limit, cfg.CRUISE_SPEED):.0f})  obstacle {gap_txt}  "
                f"light {str(light).split('.')[-1] if light else '-'}",
                f"lane offset {true_offset:+.2f} m (camera {lane.offset:+.2f}, conf "
                f"{lane.confidence:.1f}{', steering' if used_vision else ''})  "
                f"goal {route.remaining():4.0f} m  collisions {len(metrics.collisions)}",
                f"next sign {rules.next_text:<12} | LiDAR {len(points):5d} pts | "
                f"steer {cmd.steer:+.2f} brk {cmd.brake:.2f} | "
                f"safety {'BRAKING' if guard.brake else 'armed'}"], marks,
                car_sprite, (bb.location.x, bb.location.y), chase, chase_big,
                nav.render(route, tf, speed, min(speed_limit, cfg.CRUISE_SPEED)) if show_nav else None)

            if frames_saved < 40 and metrics.t >= 8.0 * frames_saved + 4.0:   # screenshots for the report
                pygame.image.save(screen, os.path.join(
                    frame_dir, f"{args.scenario or args.mode}_{frames_saved:02d}_{plan.state}.png"))
                frames_saved += 1
            frame_no += 1
            if video_dir and frame_no % max(1, round(cfg.FPS / args.record)) == 0:
                pygame.image.save(screen, os.path.join(video_dir, f"frame_{video_n:05d}.jpg"))
                video_n += 1

            # ---- route handling ---------------------------------------------------
            arrived = plan.state == "ARRIVED" and speed < 0.3
            moving_expected = (not red and plan.state != "ARRIVED"
                               and plan.state not in ("STOP_SIGN", "YIELD", "CROSSWALK"))
            stuck_time = stuck_time + cfg.DT if (speed < 0.2 and moving_expected) else 0.0
            if arrived:
                metrics.routes_completed += 1
                metrics.route_fraction.append(1.0)
                events.note(metrics.t, f"destination {metrics.routes_completed} reached")
            elif stuck_time > 90.0 or skip_route or pick_now:
                metrics.route_fraction.append(route.fraction())
                print("New destination chosen" if pick_now else
                      "Route skipped" if skip_route else "Stuck for 90 s, giving up on this route",
                      flush=True)
            if arrived or stuck_time > 90.0 or skip_route or pick_now:
                stuck_time, offset = 0.0, 0.0
                if not pick_now and args.routes and len(metrics.route_fraction) >= args.routes:
                    route = None
                    return
                route = new_route(force_pick=pick_now)
                if ui["window_reset"]:                 # back from the map: reopen the driving window
                    screen = pygame.display.set_mode((cfg.CAM_W + BEV, cfg.CAM_H + HUD_H))
                    pygame.display.set_caption("CARLA autonomous car")
                    ui["window_reset"] = False
                events.note(metrics.t, f"new route planned: {route.remaining():.0f} m, "
                                       f"{route.describe()}")
            if args.duration and metrics.t >= args.duration:
                print("Time limit reached", flush=True)
                return
    finally:
        if route is not None and metrics.routes_started > len(metrics.route_fraction):
            metrics.route_fraction.append(route.fraction())
        print("\n===== RESULTS =====\n" + metrics.close(
            safety.interventions, events.summary() + "\n" + RuleTracker([], stats=rule_stats).summary()),
              flush=True)
        print("Log:", metrics.csv_path, flush=True)
        try:
            if pedestrian is not None:
                pedestrian.destroy()
            if sensors:
                sensors.destroy()
            world_setup.destroy_traffic(client, world, *traffic)
            for a in extra + ([car] if car else []):
                a.destroy()
        finally:
            tm.set_synchronous_mode(False)
            world.apply_settings(original)
            pygame.quit()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["nav", "lane"], default="nav")
    ap.add_argument("--scenario", choices=["parked", "full", "signs"], default=None)
    ap.add_argument("--traffic", type=int, default=15, help="number of other vehicles")
    ap.add_argument("--walkers", type=int, default=8, help="number of pedestrians")
    ap.add_argument("--routes", type=int, default=3, help="stop after this many routes (0 = never)")
    ap.add_argument("--duration", type=float, default=0, help="stop after this many simulated seconds")
    ap.add_argument("--town", default="Town10HD_Opt",
                    help="CARLA town (default: Town10HD_Opt, the downtown city; e.g. Town03_Opt)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pick", action="store_true",
                    help="choose each destination by clicking on a map of the town")
    ap.add_argument("--goal", default=None, help="first destination as map coordinates x,y (metres)")
    ap.add_argument("--record", type=int, default=0, metavar="FPS",
                    help="save the window this many times per simulated second (e.g. 10) for a video")
    run(ap.parse_args())


###############################################################################
# FILE: config.py
###############################################################################

"""All tunable parameters in one place."""

# --- connection -----------------------------------------------------------
HOST = "127.0.0.1"      # not "localhost": on Windows that can break the sensor stream
PORT = 2000
TM_PORT = 8000

# --- simulation -----------------------------------------------------------
FPS = 20
DT = 1.0 / FPS

# --- sensors --------------------------------------------------------------
CAM_W, CAM_H, CAM_FOV = 640, 360, 90.0
CAM_X, CAM_Z = 1.5, 1.6              # camera position on the car (m)
CHASE_X, CHASE_Z, CHASE_PITCH = -7.0, 3.0, -15.0   # chase camera behind the car (m, m, deg down)
LIDAR_Z = 2.4                         # LiDAR height above the car origin (m)
LIDAR_RANGE = 50.0
LIDAR_CHANNELS = 32
LIDAR_PPS = 200000
ROADLINE_TAG = 24                     # semantic tag of lane markings in CARLA 0.9.15

# --- lane detection -------------------------------------------------------
LANE_X_MIN, LANE_X_MAX, LANE_SLICE = 4.5, 24.5, 4.0
LANE_MIN_PTS = 12
LANE_DEFAULT_WIDTH = 3.5
LANE_MIN_CONF = 0.6                   # confidence needed before control uses vision
LANE_PATH_GATE = 0.7                  # max disagreement vision vs. route (m) in nav mode

# --- obstacle detection ---------------------------------------------------
GROUND_CLEARANCE = 0.4                # LiDAR points lower than this are road surface
OBST_MAX_HEIGHT = 0.2                 # above the LiDAR: ignore (bridges, signs)
CORRIDOR_HALF_WIDTH = 1.3             # half width of the swept path (m)
CAR_FRONT = 2.5                       # car origin -> front bumper (m)
OBST_RANGE = 35.0
MAX_CLOSING_EXTRA = 3.0               # closing speed estimate <= own speed + this (m/s)

# --- planning -------------------------------------------------------------
ROUTE_RES = 1.0                       # spacing of route waypoints (m)
ROUTE_MIN_LEN, ROUTE_MAX_LEN = 150.0, 800.0
CRUISE_SPEED = 40.0 / 3.6             # our own top speed (m/s); signs can only lower it
LAT_ACC_MAX = 2.0                     # limits speed in curves (m/s^2)
STOP_GAP = 6.0                        # standstill distance to an obstacle (m)
TIME_GAP = 1.2                        # following time gap (s)
AVOID_WAIT = 4.0                      # seconds blocked before trying to steer around
AVOID_SPEED = 4.0
OFFSET_RATE = 2.5                     # how fast the lateral offset may change (m/s)

# --- control --------------------------------------------------------------
WHEELBASE = 2.9
PID_KP, PID_KI = 0.5, 0.08
MAX_THROTTLE = 0.75
LOOKAHEAD_MIN, LOOKAHEAD_MAX, LOOKAHEAD_GAIN = 4.5, 12.0, 0.7

# --- traffic rules (signs and road markings) ------------------------------
DEFAULT_LIMIT = 30.0 / 3.6            # urban limit until a speed sign says otherwise (m/s)
RULE_DECEL = 2.0                      # comfortable braking for signs (m/s^2)
STOP_SIGN_WAIT = 2.0                  # full stop at a STOP line for this long (s)
YIELD_SPEED = 10.0 / 3.6              # approach speed at a yield sign (m/s)
YIELD_GAP_TIME = 4.0                  # other car arriving within this time = give way (s)
CROSSWALK_APPROACH = 12.0 / 3.6         # max speed towards an occupied zebra crossing (m/s)
CROSSWALK_LANE_HALF = 2.8             # pedestrian closer than this to our lane centre = in our way (m)
RULE_MAX_WAIT = 15.0                  # after this, only traffic inside the junction blocks us (s)

# --- navigation display -------------------------------------------------------
NAV_AVG_SPEED = 6.0                   # for the time estimate in the map: city average incl. stops (m/s)

# --- safety ---------------------------------------------------------------
TTC_BRAKE = 1.5                       # emergency brake below this time-to-collision (s)
MIN_GAP = 2.0                         # emergency brake below this gap (m)


###############################################################################
# FILE: interfaces.py
###############################################################################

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


###############################################################################
# FILE: control/__init__.py
###############################################################################

# package


###############################################################################
# FILE: control/controllers.py
###############################################################################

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


###############################################################################
# FILE: evaluation/__init__.py
###############################################################################

# package


###############################################################################
# FILE: evaluation/car_icon.py
###############################################################################

"""Top-down drawing of our car for the LiDAR view (drawn to the car's real size).

Drawn at 4x resolution and scaled down, so the edges stay smooth.
"""
import pygame

BODY = (28, 30, 34)             # obsidian black paint
BODY_EDGE = (120, 125, 135)     # light catching the body edge
GLASS = (70, 95, 125)
WHEEL = (10, 10, 10)
HEADLIGHT = (255, 245, 210)
TAILLIGHT = (220, 30, 30)


def make_car_sprite(length_px, width_px, ss=4):
    """Car pointing UP (front at the top). Returns a pygame Surface with transparency."""
    L, W = max(int(length_px * ss), 8 * ss), max(int(width_px * ss), 4 * ss)
    pad = int(0.12 * W)                               # room for wheels and mirrors
    s = pygame.Surface((W + 2 * pad, L), pygame.SRCALPHA)
    x0 = pad

    # wheels (peek out at the sides)
    wl, ww = int(0.17 * L), int(0.14 * W)
    for cy in (int(0.19 * L), int(0.78 * L)):
        for cx in (x0 - ww // 2, x0 + W - ww // 2):
            pygame.draw.rect(s, WHEEL, (cx, cy - wl // 2, ww, wl), border_radius=ww // 3)

    # body: long bonnet, rounded corners
    pygame.draw.rect(s, BODY, (x0, 0, W, L), border_radius=int(0.28 * W))
    pygame.draw.rect(s, BODY_EDGE, (x0, 0, W, L), width=max(ss, 2), border_radius=int(0.28 * W))

    # glasshouse: windscreen, roof, rear window
    inset = int(0.13 * W)
    ws_top, ws_bot = int(0.30 * L), int(0.42 * L)
    rear_top, rear_bot = int(0.70 * L), int(0.80 * L)
    pygame.draw.polygon(s, GLASS, [(x0 + inset + int(0.06 * W), ws_top), (x0 + W - inset - int(0.06 * W), ws_top),
                                   (x0 + W - inset, ws_bot), (x0 + inset, ws_bot)])
    pygame.draw.rect(s, BODY, (x0 + inset, ws_bot, W - 2 * inset, rear_top - ws_bot), border_radius=int(0.1 * W))
    pygame.draw.rect(s, (45, 48, 54), (x0 + inset + ss, ws_bot + ss, W - 2 * inset - 2 * ss,
                                       rear_top - ws_bot - 2 * ss), border_radius=int(0.08 * W))   # roof
    pygame.draw.polygon(s, GLASS, [(x0 + inset, rear_top), (x0 + W - inset, rear_top),
                                   (x0 + W - inset - int(0.07 * W), rear_bot), (x0 + inset + int(0.07 * W), rear_bot)])
    # side windows
    pygame.draw.line(s, GLASS, (x0 + inset - ss, ws_bot), (x0 + inset - ss, rear_top), max(ss, 2))
    pygame.draw.line(s, GLASS, (x0 + W - inset + ss, ws_bot), (x0 + W - inset + ss, rear_top), max(ss, 2))

    # mirrors
    my = int(0.40 * L)
    pygame.draw.ellipse(s, BODY, (x0 - pad, my, pad + ss, int(0.05 * L)))
    pygame.draw.ellipse(s, BODY, (x0 + W - ss, my, pad + ss, int(0.05 * L)))

    # lights
    hl_w, hl_h = int(0.26 * W), int(0.035 * L)
    for hx in (x0 + int(0.08 * W), x0 + W - int(0.08 * W) - hl_w):
        pygame.draw.rect(s, HEADLIGHT, (hx, int(0.012 * L), hl_w, hl_h), border_radius=hl_h // 2)
        pygame.draw.rect(s, TAILLIGHT, (hx, L - int(0.012 * L) - hl_h, hl_w, hl_h), border_radius=hl_h // 2)

    # bonnet crease lines
    for fx in (0.35, 0.65):
        pygame.draw.line(s, BODY_EDGE, (x0 + int(fx * W), int(0.07 * L)), (x0 + int(fx * W), int(0.27 * L)), max(ss // 2, 1))

    out_w = max(int((W + 2 * pad) / ss), 3)
    return pygame.transform.smoothscale(s, (out_w, max(int(L / ss), 3)))


###############################################################################
# FILE: evaluation/events.py
###############################################################################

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


###############################################################################
# FILE: evaluation/metrics.py
###############################################################################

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


###############################################################################
# FILE: perception/__init__.py
###############################################################################

# package


###############################################################################
# FILE: perception/lane_detection.py
###############################################################################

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


###############################################################################
# FILE: perception/obstacles.py
###############################################################################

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


###############################################################################
# FILE: planning/__init__.py
###############################################################################

# package


###############################################################################
# FILE: planning/behaviour.py
###############################################################################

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


###############################################################################
# FILE: planning/global_planner.py
###############################################################################

"""Global route planning: A* over CARLA's road network.

The map's lane segments become a graph (nodes = segments, edges = which segment
follows which, as reported by CARLA). A* then finds the shortest chain of segments
from the car to the destination.
"""
import heapq
import math
import random

import numpy as np

import config as cfg


def astar(edges, start, goal, pos):
    """Shortest path on a graph. edges: {node: {neighbour: cost}}, pos: {node: (x, y, z)}."""
    def h(n):
        return math.dist(pos[n], pos[goal])

    best = {start: 0.0}
    parent = {}
    heap = [(h(start), start)]
    done = set()
    while heap:
        _, n = heapq.heappop(heap)
        if n == goal:
            path = [n]
            while n in parent:
                n = parent[n]
                path.append(n)
            return path[::-1]
        if n in done:
            continue
        done.add(n)
        for m, cost in edges.get(n, {}).items():
            g = best[n] + cost
            if g < best.get(m, float("inf")):
                best[m], parent[m] = g, n
                heapq.heappush(heap, (g + h(m), m))
    return None


class GlobalPlanner:
    """Route planning over the lane segments of CARLA's topology.

    Graph nodes are lane segments (a stretch of one lane between two junction / section
    borders). An edge leads from a segment to every segment that CARLA reports as following
    it (waypoint.next() at the segment's end), so connections come from the map itself and
    not from comparing coordinates. Lane changes to a neighbouring lane in the same direction
    are edges too, where the road marking allows them (broken line) and the stretch is long
    enough; the route then switches lanes halfway along that stretch.
    """

    LANE_CHANGE_MIN = 25          # metres: no lane change on shorter stretches
    LANE_CHANGE_PENALTY = 15.0    # metres added to the cost, so the planner avoids needless changes
    LANE_CHANGE_RUN = 10          # metres driven while moving over to the other lane

    def __init__(self, carla_map, resolution=cfg.ROUTE_RES):
        self.map = carla_map
        self.res = resolution
        self.paths = {}       # segment id -> [waypoints]
        self.pos = {}         # segment id -> (x, y, z) of its end (for the A* heuristic)
        self.cost = {}        # segment id -> {following segment id: its length}
        self.by_lane = {}     # (road, section, lane) -> [segment ids]
        self.lane_changes = set()   # (from segment, to segment) edges that are lane changes
        self._build()

    def _build(self):
        ends = {}
        for sid, (wp1, wp2) in enumerate(self.map.get_topology()):
            l2 = wp2.transform.location
            path = [wp1]
            if wp1.transform.location.distance(l2) > self.res:
                nxt = wp1.next(self.res)
                while nxt and len(path) < 5000:
                    w = nxt[0]
                    if w.transform.location.distance(l2) <= self.res:
                        break
                    path.append(w)
                    nxt = w.next(self.res)
            self.paths[sid] = path
            self.pos[sid] = (l2.x, l2.y, l2.z)
            ends[sid] = wp2
            self.by_lane.setdefault((wp1.road_id, wp1.section_id, wp1.lane_id), []).append(sid)
        # Connections, found two ways (either one alone misses some in certain towns):
        # 1) what CARLA reports as following the segment's end
        for sid, wp2 in ends.items():
            edges = self.cost.setdefault(sid, {})
            for w in [wp2] + list(wp2.next(1.0)):
                nxt = self._segment_of(w)
                if nxt is not None and nxt != sid:
                    edges[nxt] = max(len(self.paths[nxt]) * self.res, 0.1)
        # 2) segments that start where this one ends (within 1 m), heading the same way
        starts = {}
        for sid, path in self.paths.items():
            loc = path[0].transform.location
            starts.setdefault((math.floor(loc.x), math.floor(loc.y)), []).append(sid)
        for sid, wp2 in ends.items():
            loc, yaw = wp2.transform.location, wp2.transform.rotation.yaw
            cx, cy = math.floor(loc.x), math.floor(loc.y)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for nxt in starts.get((cx + dx, cy + dy), ()):
                        first = self.paths[nxt][0].transform
                        if nxt == sid or first.location.distance(loc) > 1.0:
                            continue
                        if abs((first.rotation.yaw - yaw + 180.0) % 360.0 - 180.0) > 120.0:   # not the opposite direction
                            continue
                        self.cost[sid][nxt] = max(len(self.paths[nxt]) * self.res, 0.1)
        self._add_lane_changes()

    def _add_lane_changes(self):
        import carla                     # only needed here; keeps the module importable offline
        for sid, path in self.paths.items():
            if len(path) * self.res < self.LANE_CHANGE_MIN or path[0].is_junction:
                continue
            mid = path[len(path) // 2]
            for side, other in ((carla.LaneChange.Left, mid.get_left_lane()),
                                (carla.LaneChange.Right, mid.get_right_lane())):
                if other is None or other.lane_type != carla.LaneType.Driving:
                    continue
                if other.lane_id * mid.lane_id <= 0:                  # other direction
                    continue
                if mid.lane_change not in (side, carla.LaneChange.Both):   # solid line
                    continue
                to = self._segment_of(other)
                if to is None or to == sid:
                    continue
                cost = len(self.paths[to]) * self.res / 2 + self.LANE_CHANGE_PENALTY
                if cost < self.cost[sid].get(to, float("inf")):
                    self.cost[sid][to] = cost
                    self.lane_changes.add((sid, to))

    def _segment_of(self, wp):
        """Segment id containing a waypoint (None if its lane is not in the topology)."""
        ids = self.by_lane.get((wp.road_id, wp.section_id, wp.lane_id))
        if not ids:
            return None
        if len(ids) == 1:
            return ids[0]
        loc = wp.transform.location
        return min(ids, key=lambda i: min(w.transform.location.distance(loc) for w in self.paths[i]))

    def _localize(self, location):
        wp = self.map.get_waypoint(location)
        sid = self._segment_of(wp) if wp is not None else None
        if sid is None:
            return None, 0
        path = self.paths[sid]
        i = int(np.argmin([w.transform.location.distance(location) for w in path]))
        return sid, i

    def trace_route(self, start, goal):
        """List of waypoints from `start` to `goal` (carla.Location), or None."""
        s, i_s = self._localize(start)
        g, i_g = self._localize(goal)
        if s is None or g is None:
            return None
        if s == g and i_g > i_s:
            return self.paths[s][i_s:i_g + 1]
        if s == g:                                   # goal behind us on the same lane: loop round
            best = None
            for n in self.cost.get(s, {}):
                tail = astar(self.cost, n, g, self.pos)
                if tail and (best is None or self._length(tail) < self._length(best)):
                    best = tail
            nodes = [s] + best if best else None
        else:
            nodes = astar(self.cost, s, g, self.pos)
        if not nodes:
            return None
        return self._assemble(nodes, i_s, i_g)

    def _assemble(self, nodes, i_s, i_g):
        """Waypoint list along a chain of segments, switching lanes where the chain does."""
        route = list(self.paths[nodes[0]][i_s:])
        seg_start = 0                       # where the current segment's points begin in `route`
        last = len(nodes) - 1
        for k in range(1, len(nodes)):
            a, b = nodes[k - 1], nodes[k]
            path = self.paths[b]
            if (a, b) in self.lane_changes:
                keep = seg_start + (len(route) - seg_start) // 2      # change lanes halfway
                here = route[max(keep - 1, 0)].transform.location
                j = int(np.argmin([w.transform.location.distance(here) for w in path]))
                j = min(j + int(self.LANE_CHANGE_RUN / self.res), len(path) - 1)
                route = route[:keep]
                seg_start = len(route)
                route += path[j:i_g + 1] if k == last else path[j:]
            else:
                seg_start = len(route)
                route += path[:i_g + 1] if k == last else path
        return route

    def reachable(self, sid):
        """Segment ids that can be reached from segment `sid`."""
        seen, todo = {sid}, [sid]
        while todo:
            for m in self.cost.get(todo.pop(), {}):
                if m not in seen:
                    seen.add(m)
                    todo.append(m)
        return seen

    def describe(self, location):
        """Debug text: which segment a location is on and how much of the graph it reaches."""
        sid, _ = self._localize(location)
        if sid is None:
            return "a lane that is not in the road graph"
        return f"segment {sid} (reaches {len(self.reachable(sid))} of {len(self.paths)} segments)"

    def _length(self, nodes):
        return sum(len(self.paths[n]) for n in nodes)

    def random_route(self, start, tries=40):
        """Route to a random spawn point with a sensible length."""
        points = self.map.get_spawn_points()
        for _ in range(tries):
            goal = random.choice(points).location
            route = self.trace_route(start, goal)
            if route and cfg.ROUTE_MIN_LEN <= len(route) * self.res <= cfg.ROUTE_MAX_LEN:
                return route
        return None

    def lane_walk(self, start, length=2000.0):
        """No destination: just keep following the road ahead (lane-following mode)."""
        wp = self.map.get_waypoint(start)
        route = [wp]
        while len(route) * self.res < length:
            nxt = wp.next(self.res)
            if not nxt:
                break
            wp = random.choice(nxt) if len(nxt) > 1 else nxt[0]
            route.append(wp)
        return route


def curve_speed_profile(xy, cruise=cfg.CRUISE_SPEED, span=5):
    """Speed limit for every route point so that curves are taken gently."""
    n = len(xy)
    v = np.full(n, cruise)
    if n < 2 * span + 1:
        return v
    a = xy[span:-span] - xy[:-2 * span]
    b = xy[2 * span:] - xy[span:-span]
    ang = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1)))
    ds = 0.5 * (np.linalg.norm(a, axis=1) + np.linalg.norm(b, axis=1))
    kappa = ang / np.maximum(ds, 1e-3)
    v[span:-span] = np.minimum(cruise, np.sqrt(cfg.LAT_ACC_MAX / np.maximum(kappa, 1e-4)))
    return np.maximum(v, 2.0)


###############################################################################
# FILE: planning/local_planner.py
###############################################################################

"""Local planner: picks a free neighbouring lane to drive around a blocked one.

Uses the map only to know whether a same-direction lane exists next to us, and
the LiDAR to know whether that lane is actually free.
"""
import carla

import config as cfg
from perception.obstacles import box_clear, path_gap, shift_path


def _neighbour(wp, side):
    """Same-direction driving lane on the left (-1) or right (+1) of a waypoint, or None."""
    other = wp.get_left_lane() if side < 0 else wp.get_right_lane()
    if other is None or other.lane_type != carla.LaneType.Driving:
        return None
    if other.lane_id * wp.lane_id <= 0:           # opposite direction
        return None
    if not lane_change_allowed(wp, side):          # solid line painted on the road
        return None
    return other


def lane_change_allowed(wp, side):
    """Road markings: a solid line means no lane change to that side."""
    want = carla.LaneChange.Left if side < 0 else carla.LaneChange.Right
    return wp.lane_change in (want, carla.LaneChange.Both)


def find_free_offset(route_wps, idx, points, path):
    """Lateral offset (m, + = right) of a free lane beside the route, or None."""
    ahead = [route_wps[min(idx + k, len(route_wps) - 1)] for k in (0, 10, 20, 30)]
    if any(w.is_junction for w in ahead):
        return None
    for side in (-1, 1):                           # prefer overtaking on the left
        lanes = [_neighbour(w, side) for w in ahead]
        if any(l is None for l in lanes):
            continue
        offset = side * 0.5 * (ahead[0].lane_width + lanes[0].lane_width)
        if path_gap(points, shift_path(path, offset)) < 25.0:
            continue                               # that lane is blocked too
        if not box_clear(points, -12.0, 3.0, offset - 1.3, offset + 1.3):
            continue                               # someone beside / behind us there
        return offset
    return None


def can_return(points, path, current_offset):
    """True when the original lane is free ahead of and beside the car."""
    if path_gap(points, path) < 20.0:
        return False
    return box_clear(points, -8.0, 4.0, -current_offset - 1.2, -current_offset + 1.2)


###############################################################################
# FILE: planning/route_picker.py
###############################################################################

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


###############################################################################
# FILE: planning/rule_map.py
###############################################################################

"""Finds signs and road markings on the route and watches traffic at junctions.

Two sources are combined, because CARLA towns are not consistent:
  * OpenDRIVE landmarks of the HD map (stop 206, yield 205, speed limit 274)
  * sign objects placed in the world (traffic.stop, traffic.yield,
    traffic.speed_limit.NN) with their trigger area on the road
Zebra crossings come from the map's crosswalk outlines.
"""
import math

import numpy as np
import carla

import config as cfg
from planning.traffic_rules import Rule, dedupe, distance_to_polygon, point_in_polygon, split_crosswalks

STOP, YIELD, SPEED = "206", "205", "274"


def _kmh(value, unit):
    """CARLA's maps label the speed values as mph, but they are km/h (the sign objects in the
    same towns are traffic.speed_limit.30 / .60 / .90 and the Traffic Manager uses km/h)."""
    return float(value)


_CROSSWALKS = {}


def _crosswalks(amap):
    """Crosswalk outlines of the map (read once per map)."""
    if amap.name not in _CROSSWALKS:
        try:
            pts = [(p.x, p.y) for p in amap.get_crosswalks()]
        except Exception:
            pts = []
        _CROSSWALKS[amap.name] = split_crosswalks(pts)
    return _CROSSWALKS[amap.name]


def find_rules(world, amap, wps, xyz, res=cfg.ROUTE_RES):
    n = len(wps)
    xy = xyz[:, :2]
    rules = []

    def nearest(x, y, lo=0, hi=None, tol=2.5):
        hi = n if hi is None else min(hi, n)
        if hi <= lo:
            return None
        d = np.linalg.norm(xy[lo:hi] - (x, y), axis=1)
        j = int(np.argmin(d))
        return lo + j if d[j] <= tol else None

    def line_before_junction(i, look=20.0):
        """The painted stop line is where the junction starts."""
        for k in range(i, min(n, i + int(look / res))):
            if wps[k].is_junction:
                return max(k - 1, 0), wps[k].get_junction()
        return i, None

    def add(kind, i, value=0.0, source=""):
        if kind in ("stop", "yield"):
            i, junction = line_before_junction(i)
            if junction is None and source == "sign":
                return          # trigger area touched while leaving a junction: not our sign
        else:
            junction = None
        rules.append(Rule(kind, i, value, source, junction, xyz=tuple(xyz[i])))

    # 1) OpenDRIVE landmarks along the route
    seen = set()
    for i in range(0, n, 20):
        try:
            landmarks = wps[i].get_landmarks(25.0, False)
        except Exception:
            break
        for lm in landmarks:
            if lm.id in seen or lm.type not in (STOP, YIELD, SPEED):
                continue
            seen.add(lm.id)
            loc = lm.waypoint.transform.location
            j = nearest(loc.x, loc.y, i, i + 60)
            if j is None:
                continue
            if lm.type == SPEED:
                if lm.value > 0:
                    add("speed", j, _kmh(lm.value, lm.unit) / 3.6, "map")
            else:
                add("stop" if lm.type == STOP else "yield", j, source="map")

    # 2) sign objects with trigger areas
    for a in world.get_actors().filter("traffic.*"):
        tid = a.type_id
        if tid == "traffic.stop":
            kind, value = "stop", 0.0
        elif tid == "traffic.yield":
            kind, value = "yield", 0.0
        elif tid.startswith("traffic.speed_limit."):
            try:
                kind, value = "speed", float(tid.rsplit(".", 1)[1]) / 3.6
            except ValueError:
                continue
        else:
            continue
        tf, box = a.get_transform(), a.trigger_volume
        centre = tf.transform(box.location)
        reach = math.hypot(box.extent.x, box.extent.y) + 2.0
        near = np.nonzero(np.linalg.norm(xy - (centre.x, centre.y), axis=1) < reach)[0]
        inside = [int(k) for k in near
                  if box.contains(carla.Location(float(xyz[k, 0]), float(xyz[k, 1]), centre.z), tf)]
        if inside:
            add(kind, min(inside), value, "sign")

    # 3) zebra crossings painted on the road
    for poly in _crosswalks(amap):
        lo, hi = poly.min(axis=0) - 1.0, poly.max(axis=0) + 1.0
        cand = np.nonzero(np.all((xy >= lo) & (xy <= hi), axis=1))[0]
        if cand.size == 0:
            continue
        inside = cand[point_in_polygon(xy[cand, 0], xy[cand, 1], poly)]
        if inside.size:
            i = int(inside.min())
            rv = wps[i].transform.get_right_vector()
            norm = math.hypot(rv.x, rv.y) or 1.0
            rules.append(Rule("crosswalk", i, polygon=poly, xyz=tuple(xyz[i]),
                              right=(rv.x / norm, rv.y / norm)))

    return dedupe(rules)


def score(rules):
    """How interesting a route is for showing traffic rules."""
    w = {"stop": 3.0, "yield": 4.0, "crosswalk": 1.0, "speed": 0.5}
    return sum(w[r.kind] for r in rules)


class TrafficWatcher:
    """Other vehicles and pedestrians, read from the simulator a few times per second."""

    def __init__(self, world, amap, ignore_ids=()):
        self.world, self.amap = world, amap
        self.ignore = set(ignore_ids)
        self.vehicles, self.walkers = [], []
        self._frame = -10

    def refresh(self, frame, every=3):
        if frame - self._frame < every:
            return
        self._frame = frame
        actors = self.world.get_actors()
        self.vehicles = [(a.id, a.get_location(), a.get_velocity())
                         for a in actors.filter("vehicle.*") if a.id not in self.ignore]
        self.walkers = [(a.get_location(), a.get_velocity())
                        for a in actors.filter("walker.pedestrian.*")]

    def junction_busy(self, rule, wps, strict=True):
        """Traffic inside the junction, or (strict) about to enter it from another road."""
        if rule.junction is None:
            return False
        bb = rule.junction.bounding_box
        c, e = bb.location, bb.extent
        own = wps[rule.idx]
        for _, loc, vel in self.vehicles:
            dx, dy = loc.x - c.x, loc.y - c.y
            v = math.hypot(vel.x, vel.y)
            if abs(dx) < e.x + 1.0 and abs(dy) < e.y + 1.0:
                if v > 0.3:
                    return True
                continue
            if not strict or v < 1.0:
                continue
            gap = max(math.hypot(dx, dy) - max(e.x, e.y), 0.0)
            approaching = vel.x * -dx + vel.y * -dy > 0
            if approaching and gap < 35.0 and gap / v < cfg.YIELD_GAP_TIME:
                wp = self.amap.get_waypoint(loc)
                if wp is not None and wp.road_id == own.road_id and wp.lane_id == own.lane_id:
                    continue                              # behind us in our own lane
                return True
        return False

    def crosswalk_busy(self, rule, strict=True, margin=1.5):
        """A pedestrian on the crossing (or stepping onto it) who is in our lane or walking into it.

        strict=False (after a long wait): only pedestrians who are actually moving count,
        so someone standing still on the stripes cannot block us forever (the LiDAR and the
        emergency brake still protect anyone who is in the way).
        """
        bx, by = rule.xyz[0], rule.xyz[1]
        rx, ry = rule.right
        for loc, vel in self.walkers:
            if distance_to_polygon(loc.x, loc.y, rule.polygon) > margin:
                continue
            v = math.hypot(vel.x, vel.y)
            if not strict and v < 0.2:
                continue
            lat = (loc.x - bx) * rx + (loc.y - by) * ry      # metres right of our lane centre
            v_lat = vel.x * rx + vel.y * ry
            if abs(lat) < cfg.CROSSWALK_LANE_HALF:          # in our lane (or right at its edge)
                return True
            heading_in = lat * v_lat < 0 and abs(v_lat) > 0.2
            if heading_in and (abs(lat) - cfg.CROSSWALK_LANE_HALF) / abs(v_lat) < 4.0:
                return True                                  # will be in our lane within 4 s
        return False


###############################################################################
# FILE: planning/traffic_lights.py
###############################################################################

"""Traffic lights along the route.

For every light we look up where its stop line crosses our route, so the car
can start braking early instead of reacting only when it reaches the light.
The light state itself is read from the simulator (no camera classifier yet).
"""
import math

import numpy as np
import carla

import config as cfg


def find_stops(world, route_wps, route_xyz):
    """[(route index of the stop line, traffic light), ...] sorted along the route."""
    stops = []
    for light in world.get_actors().filter("traffic.traffic_light*"):
        try:
            stop_wps = light.get_stop_waypoints()
        except Exception:
            continue
        for w in stop_wps:
            loc = w.transform.location
            d = np.linalg.norm(route_xyz[:, :2] - np.array([loc.x, loc.y]), axis=1)
            i = int(np.argmin(d))
            dyaw = (route_wps[i].transform.rotation.yaw - w.transform.rotation.yaw + 180) % 360 - 180
            if d[i] < 1.5 and abs(dyaw) < 60:
                stops.append((i, light))
    return sorted(stops, key=lambda s: s[0])


def red_light_ahead(stops, idx, speed, horizon=60.0):
    """(must_stop, allowed_speed, light_state) for the next light on the route."""
    for i, light in stops:
        if i < idx - 2:
            continue                                    # already behind us
        dist = (i - idx) * cfg.ROUTE_RES - cfg.CAR_FRONT
        if dist > horizon:
            break
        state = light.get_state()
        if state == carla.TrafficLightState.Red or (
                state == carla.TrafficLightState.Yellow and dist > speed ** 2 / 8.0):
            return True, math.sqrt(2 * 2.0 * max(dist - 1.0, 0.0)), state
        return False, 0.0, state
    return False, 0.0, None


###############################################################################
# FILE: planning/traffic_rules.py
###############################################################################

"""Traffic rules from signs and road markings along the route.

Rules handled:
  stop       stop sign / STOP line: full stop at the line for 2 s, then go when the
             junction is clear
  yield      yield sign: slow down; stop at the line only if traffic is in or
             approaching the junction
  speed      speed-limit sign: drive at most at the posted limit
  crosswalk  zebra crossing painted on the road: stop before it while a
             pedestrian is on it (or about to step on it)
Solid lane lines (no lane change) are handled in planning/local_planner.py, and
turn arrows are respected automatically because routes only use legal lane
connections of the road graph.

This file is pure logic (no CARLA) so it can be tested offline. Finding the
rules on the map and watching other traffic is in planning/rule_map.py.
"""
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import config as cfg

HORIZON = 70.0            # look this far ahead for rules (m)


@dataclass
class Rule:
    kind: str                      # "stop" | "yield" | "speed" | "crosswalk"
    idx: int                       # route index of the stop line / where the rule starts
    value: float = 0.0             # speed limit in m/s (kind == "speed")
    source: str = ""               # "map" (OpenDRIVE) or "sign" (sign object in the world)
    junction: object = None        # junction after a stop / yield line (carla.Junction)
    polygon: Optional[np.ndarray] = None    # crosswalk outline, N x 2 world coordinates
    right: tuple = (0.0, 1.0)      # route's right-hand direction at the crossing (x, y)
    xyz: tuple = (0.0, 0.0, 0.0)   # world position, for drawing

    def label(self):
        if self.kind == "speed":
            return f"LIMIT {3.6 * self.value:.0f}"
        return {"stop": "STOP", "yield": "YIELD", "crosswalk": "ZEBRA"}[self.kind]


@dataclass
class RuleOutput:
    cap: float = float("inf")      # speed allowed right now because of a stop/yield/crosswalk
    state: Optional[str] = None    # STOP_SIGN | YIELD | CROSSWALK when that cap is active
    limit: float = cfg.DEFAULT_LIMIT    # speed limit to respect (m/s), incl. braking for a lower one
    next_text: str = "-"           # for the HUD, e.g. "STOP 24 m"


def braking_speed(dist, v_end=0.0, decel=cfg.RULE_DECEL):
    """Highest speed from which we can still slow to v_end within dist metres."""
    return math.sqrt(v_end * v_end + 2.0 * decel * max(dist, 0.0))


def point_in_polygon(px, py, poly):
    """Ray casting test for many points at once. poly: N x 2 (open or closed)."""
    px, py = np.asarray(px, float), np.asarray(py, float)
    inside = np.zeros(px.shape, dtype=bool)
    x0, y0 = poly[-1]
    for x1, y1 in poly:
        crosses = ((y1 > py) != (y0 > py)) & (px < (x0 - x1) * (py - y1) / ((y0 - y1) + 1e-12) + x1)
        inside ^= crosses
        x0, y0 = x1, y1
    return inside


def distance_to_polygon(px, py, poly):
    """Distance from one point to a polygon (0 inside)."""
    if point_in_polygon(np.array([px]), np.array([py]), poly)[0]:
        return 0.0
    p = np.array([px, py])
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    t = np.clip(((p - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-9), 0.0, 1.0)
    closest = a + t[:, None] * ab
    return float(np.linalg.norm(closest - p, axis=1).min())


def split_crosswalks(points):
    """CARLA returns all crosswalks as one list; each outline ends where it started."""
    polys, cur = [], []
    for p in points:
        if cur and len(cur) > 2 and math.hypot(p[0] - cur[0][0], p[1] - cur[0][1]) < 0.05:
            polys.append(np.array(cur))
            cur = []
        else:
            cur.append(p)
    if len(cur) > 2:
        polys.append(np.array(cur))
    return polys


def dedupe(rules, gap=12):
    """The same sign can come from the map and from the sign object: keep one."""
    out = []
    for r in sorted(rules, key=lambda r: (r.idx, r.source != "map")):
        if any(o.kind == r.kind and abs(o.idx - r.idx) < gap for o in out):
            continue
        out.append(r)
    return out


def new_stats():
    return {"stops": 0, "stop_violations": 0, "yields_waited": 0,
            "yields_passed": 0, "crosswalk_stops": 0}


class RuleTracker:
    """Decides, every frame, what the signs and markings ahead require."""

    def __init__(self, rules, limit=cfg.DEFAULT_LIMIT, res=cfg.ROUTE_RES, stats=None):
        self.rules = sorted(rules, key=lambda r: r.idx)
        self.res = res
        self.limit = limit
        self.done = set()               # index into self.rules
        self.wait = {}                  # seconds stopped at a line
        self.notes = []                 # messages for the event log (drained by main)
        self.stats = stats if stats is not None else new_stats()
        self._crosswalk_holding = set()

    def _dist(self, rule, idx):
        """Front bumper to the line, in metres (negative = already past)."""
        return (rule.idx - idx) * self.res - cfg.CAR_FRONT

    def update(self, idx, speed, junction_busy, crosswalk_busy, dt=cfg.DT) -> RuleOutput:
        """
        junction_busy(rule, strict) -> True if traffic is in / approaching the junction
                                       (strict=False: only count traffic already inside)
        crosswalk_busy(rule, strict) -> True if a pedestrian is on the crossing in or heading
                                       into our lane (strict=False: only moving pedestrians)
        """
        out = RuleOutput(limit=min(self.limit, cfg.CRUISE_SPEED))
        nearest = None
        for k, r in enumerate(self.rules):
            if k in self.done:
                continue
            d = self._dist(r, idx)
            if d > HORIZON:
                break

            if r.kind == "speed":
                if d <= 0.0:
                    if abs(r.value - self.limit) > 0.1:
                        self.notes.append(f"speed limit sign: now {3.6 * r.value:.0f} km/h")
                    self.limit = r.value
                    self.done.add(k)
                    out.limit = min(self.limit, cfg.CRUISE_SPEED)
                elif r.value < out.limit:          # slow down before a lower limit
                    out.limit = min(out.limit, braking_speed(d, r.value))

            elif r.kind == "stop":
                if d < -3.0:
                    if self.wait.get(k, 0.0) < cfg.STOP_SIGN_WAIT:
                        self.stats["stop_violations"] += 1
                        self.notes.append("STOP sign passed WITHOUT a full stop")
                    self.done.add(k)
                    continue
                cap = braking_speed(d - 0.5)
                if d < 3.0 and speed < 0.15:
                    w = self.wait.get(k, 0.0) + dt
                    self.wait[k] = w
                    if w >= cfg.STOP_SIGN_WAIT:
                        if junction_busy(r, w < cfg.RULE_MAX_WAIT):
                            if abs(w - cfg.STOP_SIGN_WAIT) < dt:
                                self.notes.append("STOP sign: stopped, waiting for crossing traffic")
                        else:
                            self.stats["stops"] += 1
                            self.notes.append(f"STOP sign: full stop for {w:.1f} s, junction clear, going")
                            self.done.add(k)
                            continue
                    cap = 0.0
                if cap < out.cap:
                    out.cap, out.state = cap, "STOP_SIGN"

            elif r.kind == "yield":
                if d < 0.0:                            # in the junction: never stop here
                    if k not in self.wait:
                        self.stats["yields_passed"] += 1
                        self.notes.append("YIELD sign: way was clear, passed without stopping")
                    self.done.add(k)
                    continue
                cap = braking_speed(d, cfg.YIELD_SPEED)
                if d < 25.0:
                    w = self.wait.get(k)
                    strict = w is None or w < cfg.RULE_MAX_WAIT
                    if junction_busy(r, strict):
                        if w is None:
                            self.stats["yields_waited"] += 1
                            self.notes.append("YIELD sign: traffic in the junction, giving way")
                            w = 0.0
                        self.wait[k] = w + (dt if speed < 0.15 else 0.0)
                        cap = braking_speed(d - 0.5)
                if cap < out.cap:
                    out.cap, out.state = cap, "YIELD"

            elif r.kind == "crosswalk":
                if d < 0.5:                            # on or past it: keep going
                    if d < -8.0:
                        self.done.add(k)
                    continue
                w = self.wait.get(k, 0.0)
                if crosswalk_busy(r, w < cfg.RULE_MAX_WAIT):
                    if speed < 0.15:
                        self.wait[k] = w + dt
                    if k not in self._crosswalk_holding:
                        self._crosswalk_holding.add(k)
                        self.stats["crosswalk_stops"] += 1
                        self.notes.append("ZEBRA crossing: pedestrian on it, stopping before the stripes")
                    cap = min(braking_speed(d - 1.0), cfg.CROSSWALK_APPROACH)   # creep up, then stop
                    if cap < out.cap:
                        out.cap, out.state = cap, "CROSSWALK"

            if nearest is None and r.kind != "speed":
                nearest = f"{r.label()} {max(d, 0.0):.0f} m"
        out.next_text = nearest or "-"
        return out

    def summary(self):
        s = self.stats
        return (f"Stop signs                : {s['stops']} full stops, {s['stop_violations']} violations\n"
                f"Yield signs               : {s['yields_waited']} gave way, {s['yields_passed']} way clear\n"
                f"Zebra crossings           : {s['crosswalk_stops']} stops for pedestrians")


###############################################################################
# FILE: safety/__init__.py
###############################################################################

# package


###############################################################################
# FILE: safety/ttc_monitor.py
###############################################################################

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


###############################################################################
# FILE: scenarios/__init__.py
###############################################################################

# package


###############################################################################
# FILE: scenarios/full_demo.py
###############################################################################

"""Full-integration demo: one drive that exercises every subsystem.

  * start on a straight multi-lane road, a parked car blocks our lane 45 m ahead
      -> LiDAR obstacle detection, FOLLOW, AVOID (lane change) and return
  * A* route to a random destination through traffic and pedestrians
      -> global planning, traffic lights, adaptive cruise control
  * later, a pedestrian steps onto the road in front of the car
      -> obstacle detection of a person, stop / emergency brake, then continue
  * the camera lane detector corrects the steering the whole time
"""
import random

import carla

from scenarios import world_setup

PED_SPEED = 1.6           # m/s, brisk walk
PED_MIN_DISTANCE = 80.0   # metres driven before the pedestrian may appear (parked car is done)
PED_MIN_TIME = 20.0       # seconds into the run


def setup_parked_car(world, amap, car, events, t=0.0):
    parked = world_setup.spawn_parked_car(world, amap.get_waypoint(car.get_location()))
    if parked:
        events.note(t, "parked car placed in our lane 45 m ahead")
    return parked


class PedestrianCrossing:
    """Spawns one pedestrian who walks across our lane in front of the car."""

    def __init__(self, world, events):
        self.world = world
        self.events = events
        self.walker = None
        self.done = False             # triggered already (only once per run)
        self.t_start = 0.0
        self.min_speed = None
        self.direction = None
        self.reported = False

    # -- trigger -------------------------------------------------------------
    def maybe_start(self, t, distance_driven, speed, state, offset, route, res):
        if self.done or t < PED_MIN_TIME or distance_driven < PED_MIN_DISTANCE:
            return
        for rule in getattr(route, "rules", []):           # prefer a zebra crossing ahead
            ahead = (rule.idx - route.idx) * res
            if rule.kind == "crosswalk" and 20.0 < ahead < 45.0 and speed > 2.0:
                if self._spawn_at_crosswalk(rule, route):
                    self.done, self.t_start = True, t
                    self.events.note(t, f"pedestrian starts across the zebra crossing {ahead:.0f} m ahead")
                return
        if state != "LANE_KEEP" or abs(offset) > 0.05 or speed < 4.0:
            return
        ahead = max(25.0, 4.0 * speed)                       # metres ahead of the car
        i0 = route.idx
        i1 = min(route.idx + int((ahead + 12.0) / res), len(route.wps) - 1)
        if i1 - i0 < int(ahead / res) or any(w.is_junction for w in route.wps[i0:i1 + 1:2]):
            return                                           # not on a clean straight
        for extra in (0.0, 5.0, 10.0):
            wp = route.wps[min(i0 + int((ahead + extra) / res), len(route.wps) - 1)]
            if self._spawn(wp):
                self.done = True
                self.t_start = t
                self.events.note(t, f"pedestrian steps onto the road {ahead + extra:.0f} m ahead")
                return

    def _spawn_at_crosswalk(self, rule, route):
        """Put the pedestrian on the kerb at the right-hand end of the stripes."""
        wp = route.wps[rule.idx]
        right = wp.transform.get_right_vector()
        base = wp.transform.location
        reach = max(((x - base.x) * right.x + (y - base.y) * right.y) for x, y in rule.polygon)
        loc = base + carla.Location(x=right.x * (reach + 0.8), y=right.y * (reach + 0.8), z=1.0)
        return self._spawn_at(loc, wp, right)

    def _spawn(self, wp):
        right = wp.transform.get_right_vector()
        loc = wp.transform.location + carla.Location(
            x=right.x * (wp.lane_width / 2 + 1.5), y=right.y * (wp.lane_width / 2 + 1.5), z=1.0)
        return self._spawn_at(loc, wp, right)

    def _spawn_at(self, loc, wp, right):
        bps = list(self.world.get_blueprint_library().filter("walker.pedestrian.*"))
        bp = random.choice(bps)
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        walker = self.world.try_spawn_actor(bp, carla.Transform(loc, wp.transform.rotation))
        if walker is None:
            return False
        self.walker = walker
        self.direction = carla.Vector3D(-right.x, -right.y, 0.0)   # walk to the left, across our lane
        return True

    # -- every frame ---------------------------------------------------------
    def update(self, t, speed, car_location, collided_with_walker):
        if self.walker is None:
            return
        self.walker.apply_control(carla.WalkerControl(direction=self.direction, speed=PED_SPEED))
        if t - self.t_start < 12.0:
            self.min_speed = speed if self.min_speed is None else min(self.min_speed, speed)
        elif not self.reported:
            self.reported = True
            if collided_with_walker:
                self.events.note(t, "pedestrian crossing: COLLISION")
            else:
                self.events.note(t, f"pedestrian crossing handled, slowest speed "
                                    f"{3.6 * self.min_speed:.1f} km/h, no collision")
        behind = self.walker.get_location().distance(car_location) > 30.0
        if (t - self.t_start > 15.0 and behind) or t - self.t_start > 40.0:
            self.walker.destroy()
            self.walker = None

    def destroy(self):
        if self.walker is not None:
            self.walker.destroy()
            self.walker = None


###############################################################################
# FILE: scenarios/world_setup.py
###############################################################################

"""Everything that talks to CARLA to set a scene up: cleaning, ego car, sensors, traffic."""
import queue
import random

import carla

import config as cfg


def clean_world(client, world):
    """Remove cars, walkers and sensors left over from earlier runs."""
    actors = world.get_actors()
    for c in actors.filter("controller.ai.walker"):
        c.stop()
    ids = [a.id for pattern in ("sensor.*", "controller.*", "vehicle.*", "walker.*")
           for a in actors.filter(pattern)]
    if ids:
        client.apply_batch_sync([carla.command.DestroyActor(i) for i in ids], False)


def _has_side_lane(wp):
    for other, side in ((wp.get_left_lane(), carla.LaneChange.Left),
                        (wp.get_right_lane(), carla.LaneChange.Right)):
        if other and other.lane_type == carla.LaneType.Driving and other.lane_id * wp.lane_id > 0:
            if wp.lane_change in (side, carla.LaneChange.Both):      # broken line: may change
                return True
    return False


def pick_spawn(world, need_side_lane=False):
    """A spawn point; optionally one on a straight multi-lane stretch (obstacle test)."""
    amap = world.get_map()
    points = amap.get_spawn_points()
    random.shuffle(points)
    if not need_side_lane:
        return points[0]
    for p in points:
        wp = amap.get_waypoint(p.location)
        ok = True
        for d in range(0, 90, 10):
            nxt = wp.next(d) if d else [wp]
            if not nxt or nxt[0].is_junction or not _has_side_lane(nxt[0]):
                ok = False
                break
        if ok:
            return p
    return points[0]


# Our car. CARLA 0.9.15 has no Mercedes S-Class; the closest Mercedes saloon-style model is
# the 2020 C-Class coupe. Falls back to the next one if a model is missing.
EGO_MODELS = ["vehicle.mercedes.coupe_2020", "vehicle.mercedes.coupe", "vehicle.tesla.model3"]
EGO_COLOUR = "20,20,22"          # obsidian black


def spawn_ego(world, spawn):
    lib = world.get_blueprint_library()
    names = {b.id for b in lib.filter("vehicle.*")}
    model = next(m for m in EGO_MODELS if m in names)
    bp = lib.find(model)
    if bp.has_attribute("color"):
        bp.set_attribute("color", EGO_COLOUR)
    bp.set_attribute("role_name", "hero")
    print("Ego car:", model, flush=True)
    car = None
    for _ in range(10):
        car = world.try_spawn_actor(bp, spawn)
        if car:
            break
        spawn = random.choice(world.get_map().get_spawn_points())
    if car is None:
        raise RuntimeError("Could not spawn the ego car")
    return car


class Sensors:
    """Front RGB + semantic camera, chase camera, LiDAR and collision sensor on the ego car."""

    def __init__(self, world, car):
        lib = world.get_blueprint_library()
        cam_tf = carla.Transform(carla.Location(x=cfg.CAM_X, z=cfg.CAM_Z))
        self.actors = []
        self.queues = {}

        for name, kind in (("rgb", "sensor.camera.rgb"),
                           ("seg", "sensor.camera.semantic_segmentation")):
            bp = lib.find(kind)
            bp.set_attribute("image_size_x", str(cfg.CAM_W))
            bp.set_attribute("image_size_y", str(cfg.CAM_H))
            bp.set_attribute("fov", str(cfg.CAM_FOV))
            self._add(world, name, bp, cam_tf, car)

        # chase camera behind and above the car, so the window shows our car itself
        bp = lib.find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(cfg.CAM_W))
        bp.set_attribute("image_size_y", str(cfg.CAM_H))
        bp.set_attribute("fov", "90")
        chase_tf = carla.Transform(carla.Location(x=cfg.CHASE_X, z=cfg.CHASE_Z),
                                   carla.Rotation(pitch=cfg.CHASE_PITCH))
        self._add(world, "chase", bp, chase_tf, car)

        bp = lib.find("sensor.lidar.ray_cast")
        bp.set_attribute("range", str(cfg.LIDAR_RANGE))
        bp.set_attribute("channels", str(cfg.LIDAR_CHANNELS))
        bp.set_attribute("points_per_second", str(cfg.LIDAR_PPS))
        bp.set_attribute("rotation_frequency", str(cfg.FPS))
        bp.set_attribute("upper_fov", "5")
        bp.set_attribute("lower_fov", "-25")
        self._add(world, "lidar", bp, carla.Transform(carla.Location(z=cfg.LIDAR_Z)), car)

        self.collisions = queue.Queue()
        col = world.spawn_actor(lib.find("sensor.other.collision"), carla.Transform(), attach_to=car)
        col.listen(lambda e: self.collisions.put(e.other_actor.type_id if e.other_actor else "static"))
        self.actors.append(col)

    def _add(self, world, name, bp, tf, car, attachment=None):
        if attachment is None:
            actor = world.spawn_actor(bp, tf, attach_to=car)
        else:
            actor = world.spawn_actor(bp, tf, attach_to=car, attachment_type=attachment)
        q = queue.Queue()
        actor.listen(q.put)
        self.actors.append(actor)
        self.queues[name] = q

    def read(self, frame, timeout=30.0):
        """Data of all sensors for this simulation frame, or None if something is late."""
        out = {}
        for name, q in self.queues.items():
            while True:
                try:
                    data = q.get(timeout=timeout)
                except queue.Empty:
                    return None
                if data.frame >= frame:
                    out[name] = data
                    break
        return out

    def destroy(self):
        for a in self.actors:
            a.stop()
        for a in self.actors:
            a.destroy()


def spawn_traffic(client, world, tm, n_vehicles, n_walkers, ego_location, cross_factor=0.1):
    """Autopilot vehicles and walking pedestrians. Returns ids to destroy later."""
    lib = world.get_blueprint_library()
    ids = []

    if n_vehicles > 0:
        bps = [b for b in lib.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4]
        points = [p for p in world.get_map().get_spawn_points()
                  if p.location.distance(ego_location) > 15.0]
        random.shuffle(points)
        batch = []
        for p in points[:n_vehicles]:
            bp = random.choice(bps)
            if bp.has_attribute("color"):
                bp.set_attribute("color", random.choice(bp.get_attribute("color").recommended_values))
            batch.append(carla.command.SpawnActor(bp, p).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())))
        ids += [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]

    walker_ids, controller_ids = [], []
    if n_walkers > 0:
        try:
            bps = lib.filter("walker.pedestrian.*")
            batch = []
            for _ in range(n_walkers):
                loc = world.get_random_location_from_navigation()
                if loc is not None:
                    batch.append(carla.command.SpawnActor(random.choice(bps), carla.Transform(loc)))
            walker_ids = [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]
            ctrl = lib.find("controller.ai.walker")
            batch = [carla.command.SpawnActor(ctrl, carla.Transform(), w) for w in walker_ids]
            controller_ids = [r.actor_id for r in client.apply_batch_sync(batch, True) if not r.error]
            world.tick()
            world.set_pedestrians_cross_factor(cross_factor)   # share of walkers crossing roads
            for c in world.get_actors(controller_ids):
                c.start()
                c.go_to_location(world.get_random_location_from_navigation())
                c.set_max_speed(1.4)
        except Exception as e:                      # walkers are optional
            print("Walkers not spawned:", e, flush=True)

    print(f"Traffic: {len(ids)} vehicles, {len(walker_ids)} pedestrians", flush=True)
    return ids, walker_ids, controller_ids


def spawn_parked_car(world, ego_wp, distance=45.0):
    """A stopped car in our own lane, for the obstacle-avoidance test."""
    nxt = ego_wp.next(distance)
    if not nxt:
        return None
    tf = nxt[0].transform
    tf.location.z += 0.5
    bp = world.get_blueprint_library().find("vehicle.audi.tt")
    car = world.try_spawn_actor(bp, tf)
    if car:
        car.apply_control(carla.VehicleControl(hand_brake=True))
    return car


def destroy_traffic(client, world, vehicle_ids, walker_ids, controller_ids):
    for c in world.get_actors(controller_ids):
        c.stop()
    client.apply_batch_sync(
        [carla.command.DestroyActor(i) for i in controller_ids + walker_ids + vehicle_ids], False)


###############################################################################
# FILE: tests/test_offline.py
###############################################################################

"""Checks of the maths that need no CARLA.  Run:  python tests/test_offline.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as cfg
from interfaces import Obstacle
from perception.lane_detection import LaneDetector
from perception.obstacles import ObstacleTracker, filter_lidar, path_gap, shift_path, box_clear
from planning.global_planner import astar, curve_speed_profile
from planning.behaviour import Behaviour
from control.controllers import SpeedPID, lookahead_point, pure_pursuit
from safety.ttc_monitor import SafetyMonitor
from evaluation.events import EventLog, HOLD_FRAMES
from planning.traffic_rules import (Rule, RuleTracker, dedupe, distance_to_polygon,
                                    point_in_polygon, split_crosswalks)


def lane_image(det, centre_fn, width=3.5, dashed_right=False):
    """Synthetic segmentation image with two lane lines around centre_fn(x)."""
    tags = np.zeros((cfg.CAM_H, cfg.CAM_W), dtype=np.uint8)
    for x in np.arange(4.3, 30, 0.02):
        for side in (-1, 1):
            if side == 1 and dashed_right and int(x / 3) % 2:
                continue
            for dy in (-0.07, 0, 0.07):
                u, v = det.to_pixel(x, centre_fn(x) + side * width / 2 + dy)
                if 0 <= u < cfg.CAM_W and 0 <= v < cfg.CAM_H:
                    tags[v, u] = cfg.ROADLINE_TAG
    return tags


def test_lane_straight_centred():
    det = LaneDetector()
    est = det.detect(lane_image(det, lambda x: 0.0))
    assert est.valid and est.confidence == 1.0
    assert abs(est.offset) < 0.1 and abs(est.heading) < 0.02, est


def test_lane_car_right_of_centre():
    det = LaneDetector()
    est = det.detect(lane_image(det, lambda x: -0.5))     # lane centre 0.5 m to our left
    assert est.valid and abs(est.offset - 0.5) < 0.12, est
    assert abs(est.centre_at(10.0) + 0.5) < 0.12


def test_lane_curve_right_and_dashes():
    det = LaneDetector()
    est = det.detect(lane_image(det, lambda x: 0.004 * x * x, dashed_right=True))
    assert est.valid and est.centre_at(20.0) > 1.0, est
    assert abs(est.centre_at(20.0) - 1.6) < 0.4, est.centre_at(20.0)


def test_lane_nothing_visible():
    det = LaneDetector()
    assert not det.detect(np.zeros((cfg.CAM_H, cfg.CAM_W), dtype=np.uint8)).valid


def test_pure_pursuit_signs():
    max_steer = math.radians(70)
    assert pure_pursuit((8.0, 0.0), max_steer) == 0.0
    assert pure_pursuit((8.0, 1.0), max_steer) > 0        # target on the right -> steer right
    assert pure_pursuit((8.0, -1.0), max_steer) < 0
    path = np.stack([np.arange(0, 40.0), np.zeros(40)], axis=1)
    assert lookahead_point(path, 6.0) == (6.0, 0.0)


def test_shift_path():
    path = np.stack([np.arange(0, 20.0), np.zeros(20)], axis=1)
    assert np.allclose(shift_path(path, 3.5)[:, 1], 3.5)   # + = right = +y
    # path heading to the right (+y): its right-hand side is -x
    path = np.stack([np.zeros(20), np.arange(0, 20.0)], axis=1)
    assert np.allclose(shift_path(path, 2.0)[:, 0], -2.0)


def test_path_gap():
    path = np.stack([np.arange(0, 60.0), np.zeros(60)], axis=1)
    car = np.array([[20.0, y] for y in np.linspace(-0.9, 0.9, 10)])
    assert abs(path_gap(car, path) - (20.0 - cfg.CAR_FRONT)) < 0.05
    beside = car + np.array([0.0, 3.5])
    assert path_gap(beside, path) == float("inf")
    assert path_gap(beside, shift_path(path, 3.5)) < 20
    # curved path: obstacle straight ahead is NOT on a path that turns away
    ang = np.linspace(0, math.pi / 2, 40)
    curve = np.stack([15 * np.sin(ang), 15 * (1 - np.cos(ang))], axis=1)
    wall = np.array([[25.0, y] for y in np.linspace(-1, 1, 10)])
    assert path_gap(wall, curve) == float("inf")
    on_curve = np.array([[15 * math.sin(1.0), 15 * (1 - math.cos(1.0))]] * 3)
    assert abs(path_gap(on_curve, curve) - (15.0 - cfg.CAR_FRONT)) < 0.3
    assert box_clear(car, -5, 5, -1, 1) and not box_clear(car, 15, 25, -1, 1)


def test_filter_lidar():
    raw = np.array([[10, 0, -2.4, 1],      # road surface
                    [10, 0, -1.5, 1],      # car body
                    [0.5, 0, -1.0, 1],     # our own roof
                    [10, 0, 3.0, 1]],      # bridge
                   dtype=np.float32)
    out = filter_lidar(raw)
    assert out.shape == (1, 2) and out[0, 0] == 10


def test_tracker_and_safety():
    tr, safe = ObstacleTracker(), SafetyMonitor()
    gap, speed = 30.0, 8.0
    ob = Obstacle()
    for _ in range(40):                       # standing obstacle, we approach at 8 m/s
        ob = tr.update(gap, speed)
        gap -= speed * cfg.DT
    assert abs(ob.closing_speed - 8.0) < 0.3 and ob.lead_speed < 0.5
    assert not safe.check(ob, speed).brake    # TTC still about 1.8 s
    for _ in range(10):
        ob = tr.update(gap, speed)
        gap -= speed * cfg.DT
    assert safe.check(ob, speed).brake and safe.interventions == 1
    assert not tr.update(float("inf"), speed).found
    lead = ObstacleTracker()
    for _ in range(40):                       # car ahead at the same speed
        ob = lead.update(15.0, speed)
    assert abs(ob.lead_speed - speed) < 0.3 and ob.ttc == float("inf")


def test_astar():
    pos = {"a": (0, 0, 0), "b": (10, 0, 0), "c": (10, 10, 0), "d": (0, 10, 0), "e": (50, 50, 0)}
    edges = {"a": {"b": 10, "d": 30}, "b": {"c": 10}, "d": {"c": 10}, "c": {}}
    assert astar(edges, "a", "c", pos) == ["a", "b", "c"]
    assert astar(edges, "a", "e", pos) is None
    assert astar(edges, "a", "a", pos) == ["a"]


def test_curve_speed():
    straight = np.stack([np.arange(0, 50.0), np.zeros(50)], axis=1)
    assert np.allclose(curve_speed_profile(straight), cfg.CRUISE_SPEED)
    ang = np.linspace(0, math.pi / 2, 16)                  # 10 m radius turn
    turn = np.stack([10 * np.sin(ang), 10 * (1 - np.cos(ang))], axis=1)
    v = curve_speed_profile(np.vstack([straight[:20] - [20, 0], turn]))
    assert 3.5 < v.min() < 5.5, v.min()                    # sqrt(2 * 10) = 4.5 m/s


def test_behaviour():
    b = Behaviour()
    free = Obstacle()
    p = b.update(5.0, free, False, 8.0, 200.0, lambda: None, lambda: True)
    assert p.state == "LANE_KEEP" and p.target_speed == 8.0
    assert b.update(5.0, free, True, 8.0, 200.0, lambda: None, lambda: True).state == "STOP_LIGHT"
    lead = Obstacle(True, 12.0, 0.0, 4.0, float("inf"))
    p = b.update(6.0, lead, False, 8.0, 200.0, lambda: None, lambda: True)
    assert p.state == "FOLLOW" and p.target_speed < 6.0
    blocked = Obstacle(True, 5.5, 0.0, 0.0, float("inf"))
    for _ in range(int(cfg.AVOID_WAIT / cfg.DT) + 2):
        p = b.update(0.0, blocked, False, 8.0, 200.0, lambda: -3.5, lambda: False)
    assert p.lateral_offset == -3.5
    p = b.update(2.0, free, False, 8.0, 200.0, lambda: None, lambda: False)
    assert p.state == "AVOID" and p.target_speed <= cfg.AVOID_SPEED
    for _ in range(25):
        p = b.update(3.0, free, False, 8.0, 200.0, lambda: None, lambda: True)
    assert p.lateral_offset == 0.0
    assert b.update(0.0, free, False, 8.0, 1.0, lambda: None, lambda: True).state == "ARRIVED"


def test_pid():
    pid = SpeedPID()
    assert pid.step(8.0, 0.0)[0] > 0.5 and pid.step(8.0, 0.0)[1] == 0.0
    assert pid.step(0.0, 5.0) == (0.0, 0.5)
    pid.reset()
    assert pid.step(2.0, 8.0)[1] > 0.5


def test_event_log():
    out = []
    log = EventLog(out.append)
    for _ in range(30):
        log.update(0.0, "LANE_KEEP")
    assert out == []                                   # starting in LANE_KEEP is not news
    for _ in range(HOLD_FRAMES - 1):
        log.update(1.0, "FOLLOW")
    log.update(1.0, "LANE_KEEP")                       # a short flicker is ignored
    assert out == []
    for _ in range(HOLD_FRAMES):
        log.update(2.0, "STOP_LIGHT")
    assert len(out) == 1 and "LANE_KEEP -> STOP_LIGHT" in out[0]
    log.update(3.0, "EMERGENCY BRAKE")                 # reported immediately
    assert len(out) == 2 and "EMERGENCY BRAKE" in out[1]
    log.note(4.0, "pedestrian steps onto the road")
    text = log.summary()
    assert "STOP_LIGHT x1" in text and "EMERGENCY BRAKE x1" in text and "pedestrian" in text


def drive(tracker, idx0, speed_fn, frames, busy=lambda r, strict: False, walker=lambda r, strict: False):
    """Tiny simulation: the car moves along the route at the speed the rules allow."""
    idx, v, log = float(idx0), 8.0, []
    for _ in range(frames):
        out = tracker.update(int(idx), v, busy, walker)
        v = max(0.0, min(speed_fn(v), out.cap, out.limit, v + 3.0 * cfg.DT))
        if out.cap < v:
            v = out.cap
        if v < 0.05:
            v = 0.0
        idx += v * cfg.DT / cfg.ROUTE_RES
        log.append((idx, v, out))
    return log


def test_stop_sign_full_stop_then_go():
    tr = RuleTracker([Rule("stop", 100)])
    log = drive(tr, 40, lambda v: 8.0, 600)
    stopped = [v for idx, v, _ in log if v == 0.0]
    assert len(stopped) * cfg.DT >= cfg.STOP_SIGN_WAIT - 0.1          # full stop for 2 s
    stop_idx = min(idx for idx, v, _ in log if v == 0.0)
    assert 100 - (cfg.CAR_FRONT + 3.0) <= stop_idx <= 100 - cfg.CAR_FRONT + 0.5   # at the line
    assert log[-1][0] > 110 and tr.stats["stops"] == 1 and tr.stats["stop_violations"] == 0


def test_stop_sign_waits_for_traffic():
    tr = RuleTracker([Rule("stop", 100)])
    log = drive(tr, 60, lambda v: 8.0, int(6.0 / cfg.DT), busy=lambda r, strict: True)
    assert log[-1][1] == 0.0 and log[-1][0] < 100                     # still waiting at the line
    log = drive(tr, int(log[-1][0]), lambda v: 8.0, 200)              # traffic gone
    assert log[-1][0] > 110 and tr.stats["stops"] == 1


def test_stop_sign_gives_up_waiting_for_approaching_only():
    tr = RuleTracker([Rule("stop", 100)])
    log = drive(tr, 80, lambda v: 8.0, int((cfg.RULE_MAX_WAIT + 10) / cfg.DT),
                busy=lambda r, strict: strict)                        # only "approaching" traffic
    assert log[-1][0] > 100


def test_stop_violation_detected():
    tr = RuleTracker([Rule("stop", 100)])
    tr.update(90, 8.0, lambda r, s: False, lambda r, s: False)
    tr.update(106, 8.0, lambda r, s: False, lambda r, s: False)          # jumped past at speed
    assert tr.stats["stop_violations"] == 1


def test_yield_clear_and_busy():
    tr = RuleTracker([Rule("yield", 100)])
    log = drive(tr, 60, lambda v: 8.0, 300)
    assert min(v for idx, v, _ in log) > 1.0                          # never stopped
    assert min(v for idx, v, _ in log if 90 < idx < 100) <= cfg.YIELD_SPEED + 0.6
    assert tr.stats["yields_passed"] == 1
    tr = RuleTracker([Rule("yield", 100)])
    log = drive(tr, 60, lambda v: 8.0, int(8.0 / cfg.DT), busy=lambda r, strict: True)
    assert log[-1][1] == 0.0 and log[-1][0] < 100 and tr.stats["yields_waited"] == 1


def test_speed_limit_sign():
    tr = RuleTracker([Rule("speed", 50, value=60 / 3.6), Rule("speed", 150, value=20 / 3.6)],
                     limit=30 / 3.6)
    out = tr.update(10, 8.0, lambda r, s: False, lambda r, s: False)
    assert abs(out.limit - 30 / 3.6) < 1e-6
    out = tr.update(60, 8.0, lambda r, s: False, lambda r, s: False)
    assert abs(out.limit - min(60 / 3.6, cfg.CRUISE_SPEED)) < 1e-6    # never above our top speed
    out = tr.update(140, 8.0, lambda r, s: False, lambda r, s: False)    # braking for the 20 sign
    assert 20 / 3.6 < out.limit < cfg.CRUISE_SPEED
    out = tr.update(160, 8.0, lambda r, s: False, lambda r, s: False)
    assert abs(out.limit - 20 / 3.6) < 1e-6 and abs(tr.limit - 20 / 3.6) < 1e-6


def test_zebra_crossing():
    sq = np.array([[0, 0], [4, 0], [4, 8], [0, 8]], float)
    tr = RuleTracker([Rule("crosswalk", 100, polygon=sq)])
    log = drive(tr, 60, lambda v: 8.0, 500, walker=lambda r, strict: True)
    assert log[-1][1] == 0.0 and log[-1][0] < 100 - cfg.CAR_FRONT        # waits before the stripes
    assert tr.stats["crosswalk_stops"] == 1
    log = drive(tr, int(log[-1][0]), lambda v: 8.0, 200)
    assert log[-1][0] > 110


def test_polygon_helpers():
    sq = np.array([[0, 0], [4, 0], [4, 8], [0, 8]], float)
    assert list(point_in_polygon([2, 5, -1], [4, 4, 4], sq)) == [True, False, False]
    assert distance_to_polygon(2, 4, sq) == 0.0 and abs(distance_to_polygon(6, 4, sq) - 2) < 1e-9
    pts = [(0, 0), (1, 0), (1, 1), (0, 0), (5, 5), (6, 5), (6, 6), (5, 5)]
    assert [len(p) for p in split_crosswalks(pts)] == [3, 3]
    rules = dedupe([Rule("stop", 100, source="sign"), Rule("stop", 104, source="map"),
                    Rule("stop", 300), Rule("crosswalk", 101)])
    assert [(r.kind, r.idx) for r in rules] == [("stop", 104), ("crosswalk", 101), ("stop", 300)] or \
           sorted((r.kind, r.idx) for r in rules) == [("crosswalk", 101), ("stop", 100), ("stop", 300)]


def test_behaviour_obeys_rules():
    b = Behaviour()
    free = Obstacle()
    p = b.update(8.0, free, False, 8.0, 200.0, lambda: None, lambda: True,
                 rule_speed=3.0, rule_state="STOP_SIGN")
    assert p.state == "STOP_SIGN" and p.target_speed == 3.0
    p = b.update(8.0, free, False, 8.0, 200.0, lambda: None, lambda: True,
                 rule_speed=20.0, rule_state="YIELD")
    assert p.state == "LANE_KEEP"                                     # far away: no effect yet
    blocked = Obstacle(True, 5.5, 0.0, 0.0, float("inf"))
    for _ in range(int(2 * cfg.AVOID_WAIT / cfg.DT)):                 # queued at a stop sign:
        p = b.update(0.0, blocked, False, 8.0, 200.0, lambda: -3.5, lambda: False,
                     rule_speed=0.0, rule_state="STOP_SIGN")
    assert p.lateral_offset == 0.0                                    # no overtaking the queue


def test_closing_speed_capped_for_side_entry():
    tr, safe = ObstacleTracker(), SafetyMonitor()
    speed = 4.3                                      # 15 km/h
    ob = tr.update(22.5, speed)
    for gap in (21.0, 19.5, 18.0):                   # object sliding into the corridor
        ob = tr.update(gap, speed)
    assert ob.closing_speed <= speed + cfg.MAX_CLOSING_EXTRA + 1e-9
    assert not safe.check(ob, speed).brake           # no false emergency brake at 18 m


def test_zebra_approach_is_slow():
    sq = np.array([[0, 0], [4, 0], [4, 8], [0, 8]], float)
    tr = RuleTracker([Rule("crosswalk", 100, polygon=sq)])
    out = tr.update(70, 8.0, lambda r, s: False, lambda r, s: True)     # 27 m before, occupied
    assert out.state == "CROSSWALK" and out.cap <= cfg.CROSSWALK_APPROACH + 1e-9


def test_nav_turn_detection():
    sys.modules.setdefault("pygame", type(sys)("pygame"))            # the map drawing is not tested here
    from ui.nav_map import next_manoeuvre, turn_direction
    assert turn_direction(0, -90) == "left" and turn_direction(0, 90) == "right"
    assert turn_direction(170, -170) == "straight" and turn_direction(10, 0) == "straight"
    # straight 50 m, junction straight through, 30 m, junction turning right, then 40 m
    yaw = [0] * 50 + [0] * 10 + [0] * 30 + list(np.linspace(0, 90, 12)) + [90] * 40
    junc = [False] * 50 + [True] * 10 + [False] * 30 + [True] * 12 + [False] * 40
    kind, dist = next_manoeuvre(junc, yaw, 0)
    assert kind == "right" and dist == 90
    kind, dist = next_manoeuvre(junc, yaw, 95)                         # inside the turn
    assert kind == "arrive" and dist == len(yaw) - 1 - 95
    yaw_l = [90] * 20 + list(np.linspace(90, 0, 10)) + [0] * 20      # heading south, then east = left
    junc_l = [False] * 20 + [True] * 10 + [False] * 20
    assert next_manoeuvre(junc_l, yaw_l, 5) == ("left", 15)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"\nAll {len(tests)} offline tests passed.")


###############################################################################
# FILE: tools/map_probe.py
###############################################################################

"""List the traffic signs, road markings and crossings each CARLA town contains.

    python tools/map_probe.py                 # all standard towns
    python tools/map_probe.py Town03_Opt      # just one
Writes the report to logs/map_probe.txt as well.
"""
import os
import sys
from collections import Counter

import carla

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import config as cfg  # noqa: E402

TOWNS = ["Town01_Opt", "Town02_Opt", "Town03_Opt", "Town04_Opt", "Town05_Opt", "Town10HD_Opt"]
NAMES = {"206": "stop", "205": "yield", "274": "speed limit", "1000001": "traffic light",
         "294": "stop line", "293": "crosswalk"}


def tick(world):
    if world.get_settings().synchronous_mode:
        world.tick()
    else:
        world.wait_for_tick()


def probe(client, town, out):
    world = client.get_world()
    if not world.get_map().name.endswith(town):
        world = client.load_world(town)
    for _ in range(3):
        tick(world)
    amap = world.get_map()
    out(f"\n=== {amap.name} ===")
    lms = amap.get_all_landmarks()
    c = Counter((lm.type, NAMES.get(lm.type, lm.name), lm.value) for lm in lms)
    out(f"OpenDRIVE landmarks: {len(lms)}")
    for (t, name, value), n in sorted(c.items()):
        out(f"  type {t:<8} {name:<16} value {value:<6g} x{n}")
    actors = Counter(a.type_id for a in world.get_actors().filter("traffic.*"))
    out("Sign / light actors: " + ", ".join(f"{k} x{v}" for k, v in sorted(actors.items())))
    try:
        cw = amap.get_crosswalks()
        out(f"Crosswalk polygon points: {len(cw)}")
    except Exception as e:
        out(f"Crosswalks: n/a ({e})")


def main():
    lines = []

    def out(s):
        print(s, flush=True)
        lines.append(s)
    client = carla.Client(cfg.HOST, cfg.PORT)
    client.set_timeout(120.0)
    avail = [m.split("/")[-1] for m in client.get_available_maps()]
    out("Available maps: " + ", ".join(sorted(avail)))
    towns = sys.argv[1:] or [t for t in TOWNS if t in avail]
    for t in towns:
        try:
            probe(client, t, out)
        except Exception as e:
            out(f"\n=== {t} === failed: {e}")
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    with open(os.path.join(HERE, "logs", "map_probe.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()


###############################################################################
# FILE: ui/__init__.py
###############################################################################

# package


###############################################################################
# FILE: ui/nav_map.py
###############################################################################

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

