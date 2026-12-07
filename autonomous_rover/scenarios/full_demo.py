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
PED_MAX_LIMIT = 50.0 / 3.6   # m/s (50 km/h): pedestrians only appear on city streets, never on fast roads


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
    def maybe_start(self, t, distance_driven, speed, state, offset, route, res, speed_limit=None):
        if self.done or t < PED_MIN_TIME or distance_driven < PED_MIN_DISTANCE:
            return
        if speed_limit is not None and speed_limit > PED_MAX_LIMIT:
            return                                           # fast road / highway: no pedestrians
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
