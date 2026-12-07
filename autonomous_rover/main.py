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
                     V = next view (chase / driver's seat / front camera),  L = navigation map / LiDAR view,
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
from control.lights import CarLights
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
VIEWS = ("chase", "cockpit", "front")      # V cycles through these for the big view
VIEW_LABELS = {"chase": "chase camera", "cockpit": "driver's view", "front": "front camera: lane detection"}


def draw(screen, font, rgb, detector, lane, used_vision, target, points, path, hud, marks=(),
         car_sprite=None, car_offset=(0.0, 0.0), cams=None, view="chase", right_panel=None):
    screen.fill((20, 20, 20))
    front = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))      # front camera + detected lane
    if lane.valid:
        xs = np.linspace(lane.x_range[0], lane.x_range[1], 12)
        pix = [detector.to_pixel(x, lane.centre_at(x)) for x in xs]
        pygame.draw.lines(front, (0, 255, 0) if used_vision else (255, 220, 0), False, pix, 3)
    surfs = {"front": front}
    for name, img in (cams or {}).items():
        surfs[name] = pygame.surfarray.make_surface(img.swapaxes(0, 1))
    if len(surfs) == 1:
        screen.blit(front, (0, 0))
    else:
        big_name = view if view in surfs else "front"
        small_name = "front" if big_name != "front" else ("chase" if "chase" in surfs else
                                                          next(n for n in surfs if n != "front"))
        screen.blit(surfs[big_name], (0, 0))
        screen.blit(font.render(VIEW_LABELS.get(big_name, big_name) + "   (V = next view)", True,
                                (255, 255, 255), (0, 0, 0)), (10, 10))
        w, h = int(cfg.CAM_W * PIP_SCALE), int(cfg.CAM_H * PIP_SCALE)
        pip = pygame.transform.smoothscale(surfs[small_name], (w, h))
        x0, y0 = cfg.CAM_W - w - 10, 10
        pygame.draw.rect(screen, (230, 230, 230), (x0 - 2, y0 - 2, w + 4, h + 4))
        screen.blit(pip, (x0, y0))
        screen.blit(font.render(VIEW_LABELS.get(small_name, small_name), True, (255, 255, 255), (0, 0, 0)),
                    (x0, y0 + h + 4))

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



def connect(wait_s=240):
    """Connect to the CARLA server, waiting while it is still starting up."""
    import time
    t0, said = time.time(), False
    while True:
        try:
            client = carla.Client(cfg.HOST, cfg.PORT)
            client.set_timeout(20.0)
            world = client.get_world()
            client.set_timeout(60.0)
            return client, world
        except RuntimeError:
            if time.time() - t0 > wait_s:
                raise RuntimeError("No CARLA server found. Run start_carla first and wait until the "
                                   "city appears in the CARLA window, then start the demo again.")
            if not said:
                print("Waiting for CARLA to finish starting ...", flush=True)
                said = True
            time.sleep(3)


class _Tee:
    """Copy console output into logs/last_run_log.txt, so a failed start can be read later."""
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.log.flush()

    def flush(self):
        self.stream.flush()


def run(args):
    random.seed(args.seed)
    client, world = connect()
    if args.town and not world.get_map().name.endswith(args.town):
        # Load the town in a separate short-lived process: changing the town inside this
        # client makes CARLA 0.9.15 crash when the Traffic Manager is created afterwards.
        for attempt in (1, 2):
            print("Loading", args.town, "(about a minute) ...", flush=True)
            done = subprocess.run([sys.executable, "-c", LOAD_TOWN, cfg.HOST, str(cfg.PORT), args.town])
            client, world = connect()
            if world.get_map().name.endswith(args.town):
                break
            print(f"Town did not load (attempt {attempt}, code {done.returncode}).", flush=True)
        else:
            raise RuntimeError(f"CARLA could not load {args.town}. Close CARLA, run start_carla again, "
                               "wait until the city appears, then start the demo again.")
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
        view_i = 0                                   # big view: VIEWS[view_i]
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
        lights = CarLights(car)                  # brake lights and indicators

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
                    view_i = (view_i + 1) % len(VIEWS)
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
            cockpit = np.frombuffer(data["cockpit"].raw_data, dtype=np.uint8).reshape(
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
            lights.update(route, cfg.ROUTE_RES, cmd.brake, speed, offset, plan.lateral_offset,
                          hazard=guard.brake)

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
                                       route, cfg.ROUTE_RES, speed_limit)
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
                f"safety {'BRAKING' if guard.brake else 'armed'} | lights {lights.text}"], marks,
                car_sprite, (bb.location.x, bb.location.y),
                {"chase": chase, "cockpit": cockpit}, VIEWS[view_i],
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
    os.makedirs("logs", exist_ok=True)
    _log = open(os.path.join("logs", "last_run_log.txt"), "w", encoding="utf-8")
    sys.stdout, sys.stderr = _Tee(sys.stdout, _log), _Tee(sys.stderr, _log)
    try:
        run(ap.parse_args())
    except SystemExit:
        raise
    except BaseException as e:
        import traceback
        traceback.print_exc()
        print("\n*** The demo stopped:", e, "***", flush=True)
        print("Most often CARLA was not ready yet: wait until the city shows in the CARLA window, "
              "then start the demo again.", flush=True)
        sys.exit(1)
