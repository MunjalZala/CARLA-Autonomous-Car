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
    """Front RGB + semantic camera, chase camera, driver's view camera, LiDAR and collision sensor on the ego car."""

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

        # driver's view from the driver seat: steering wheel, dashboard and the road ahead
        bp = lib.find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(cfg.CAM_W))
        bp.set_attribute("image_size_y", str(cfg.CAM_H))
        bp.set_attribute("fov", str(cfg.COCKPIT_FOV))
        cockpit_tf = carla.Transform(carla.Location(x=cfg.COCKPIT_X, y=cfg.COCKPIT_Y, z=cfg.COCKPIT_Z),
                                     carla.Rotation(pitch=cfg.COCKPIT_PITCH))
        self._add(world, "cockpit", bp, cockpit_tf, car)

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
