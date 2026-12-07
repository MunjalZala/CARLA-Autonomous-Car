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
