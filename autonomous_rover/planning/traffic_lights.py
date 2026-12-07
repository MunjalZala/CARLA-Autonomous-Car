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
