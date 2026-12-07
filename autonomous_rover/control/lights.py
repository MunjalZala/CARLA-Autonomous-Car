"""Brake lights and turn indicators for the ego car.

Every frame we decide which lights should be on and send them to CARLA with
vehicle.set_light_state(). CARLA makes the indicators blink by itself.

  * brake lights  - whenever the brake is pressed, and while standing still
  * indicators    - before and during a turn at a junction (from the route),
                    before a lane change the route needs,
                    and while moving out around / back in after a parked car
  * hazard lights - both indicators during an emergency brake
  * side lights   - always on, so the car looks "switched on"
"""
from ui.nav_map import next_manoeuvre, turn_direction

SIGNAL_TURN_M = 30.0        # start indicating this many metres before a junction turn
SIGNAL_LANE_M = 25.0        # ... and before a lane change on the route
SIGNAL_OFFSET_M = 0.3       # moving sideways by more than this (AVOID) counts as a lane change
BRAKE_ON = 0.05             # brake pedal above this lights the brake lamps
STANDSTILL = 0.3            # m/s


def _current_junction_turn(in_junction, yaw, idx):
    """'left'/'right'/'straight' for the junction the car is in now, else None."""
    n = len(yaw)
    if not (0 <= idx < n) or not in_junction[idx]:
        return None
    j = idx
    while j > 0 and in_junction[j - 1]:
        j -= 1
    k = idx
    while k < n and in_junction[k]:
        k += 1
    return turn_direction(yaw[max(j - 2, 0)], yaw[min(k + 2, n - 1)])


def _lane_change_ahead(wps, idx, res, look_m=SIGNAL_LANE_M):
    """'left'/'right' if the route switches lanes (outside a junction) within look_m, else None."""
    end = min(len(wps) - 1, idx + int(look_m / res))
    for i in range(max(idx, 0), end):
        a, b = wps[i], wps[i + 1]
        if a.is_junction or b.is_junction:
            continue
        if a.road_id == b.road_id and a.lane_id != b.lane_id:
            r = a.transform.get_right_vector()
            la, lb = a.transform.location, b.transform.location
            side = (lb.x - la.x) * r.x + (lb.y - la.y) * r.y
            if abs(side) < 1.5:            # lane renumbered (lane added/removed), not a real change
                continue
            return "right" if side > 0 else "left"
    return None


def indicator(route_info, idx, res, offset_now=0.0, offset_target=0.0):
    """Which indicator should blink: 'left', 'right' or None.

    route_info: (wps, in_junction, yaw) for the current route.
    offset_now / offset_target: lateral shift from the route in metres (+ = right), as used by AVOID.
    """
    wps, in_junction, yaw = route_info
    # 1) moving out around an obstacle or back into the lane
    shift = offset_target - offset_now
    if abs(shift) > SIGNAL_OFFSET_M:
        return "right" if shift > 0 else "left"
    # 2) turning inside a junction right now
    now = _current_junction_turn(in_junction, yaw, idx)
    if now in ("left", "right"):
        return now
    # 3) a turn coming up
    kind, dist = next_manoeuvre(in_junction, yaw, idx, res)
    if kind in ("left", "right") and dist < SIGNAL_TURN_M:
        return kind
    # 4) a lane change the route needs
    return _lane_change_ahead(wps, idx, res)


def brake_light(brake, speed):
    return brake > BRAKE_ON or speed < STANDSTILL


class CarLights:
    """Keeps the CARLA light state of one vehicle in step with what the car is doing."""

    def __init__(self, vehicle):
        import carla
        self.carla = carla
        self.vehicle = vehicle
        self.state = None
        self._route_id, self._info = None, None
        self.text = "-"

    def _route_info(self, route):
        if self._route_id != id(route):
            self._route_id = id(route)
            self._info = (route.wps,
                          [w.is_junction for w in route.wps],
                          [w.transform.rotation.yaw for w in route.wps])
        return self._info

    def update(self, route, res, brake, speed, offset_now, offset_target, hazard=False):
        L = self.carla.VehicleLightState
        flags = int(L.Position)
        side = None
        if hazard:
            flags |= int(L.LeftBlinker) | int(L.RightBlinker)
        else:
            side = indicator(self._route_info(route), route.idx, res, offset_now, offset_target)
            if side == "left":
                flags |= int(L.LeftBlinker)
            elif side == "right":
                flags |= int(L.RightBlinker)
        braking = brake_light(brake, speed)
        if braking:
            flags |= int(L.Brake)
        parts = (["hazard"] if hazard else [f"{side} indicator"] if side else []) + (["brake"] if braking else [])
        self.text = ", ".join(parts) if parts else "-"
        if flags != self.state:
            self.state = flags
            try:
                self.vehicle.set_light_state(L(flags))
            except RuntimeError:
                pass                      # vehicle without light support: ignore

    def off(self):
        try:
            self.vehicle.set_light_state(self.carla.VehicleLightState(self.carla.VehicleLightState.NONE))
        except RuntimeError:
            pass
