"""Optional full-footprint paths for two Encounter bots on each selected team."""
from dataclasses import dataclass
import math

import numpy as np

from .bot_navigation import Navigation
from .navigation_cache import sample_coordinates

# Heading zero is world +Z. Each directed motion advances along the chassis heading.
DIRECTIONS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
MAX_CELLS = Navigation.MAX_CELLS
MAX_ROUTE_ACTIONS = 2048
MAX_PROFILES = 14


def _distance(first, second):
    return math.hypot(first[0] - second[0], first[2] - second[2])


class _MapGrid:
    @classmethod
    def build(cls, world, nav, point, entities):
        low_x, low_z, high_x, high_z = nav.bounds
        width, depth = high_x - low_x, high_z - low_z
        cell = max(1., math.ceil(4 * math.sqrt(width * depth / MAX_CELLS)) / 4)
        while math.ceil(width / cell) * math.ceil(depth / cell) > MAX_CELLS:
            cell += .25
        nx, nz = math.ceil(width / cell), math.ceil(depth / cell)
        xs, zs = sample_coordinates(nav.bounds, cell, nx, nz)
        heights = world._terrain_heights(xs.ravel(), zs.ravel()).reshape(nz, nx)
        yield
        scenes = [world.assets_for(e) for e in entities]
        height = max(float(vertices[:, 1].max()) + 1 for scene in scenes
                     for name, vertices in scene.tank_shapes if name != scene.turret_node)
        # A disc around each grid sample covers every corner of its square.
        radius = cell * math.sqrt(.5) + .001
        raster = yield from Navigation._raster(world, nav.bounds, cell, nx, nz, radius, height,
                                              nav.slope, heights)
        free = ~raster['base']
        for i, key in enumerate(raster['keys']):
            if int(key) not in nav.removed:
                begin, end = raster['offsets'][i:i + 2]
                free.flat[raster['indices'][begin:end]] = False
        inside = (xs - point.position[0]) ** 2 + (zs - point.position[2]) ** 2 <= max(0., point.radius - 3.) ** 2
        return cls(nav.bounds, heights, free, cell, nav.slope, inside)

    def __init__(self, bounds, heights, free, cell, slope, inside):
        self.free = free
        self.inside = inside.ravel()
        self.nz, self.nx = free.shape
        self.cell = cell
        self.geometry = Navigation(bounds, heights, ~free, cell=cell, slope=slope)


class _HeadingField:
    """Shortest forward/turn action count to an interior capture cell at each pose."""

    def __init__(self, grid):
        self.grid = grid
        self.size = grid.free.size
        self.free = []
        self.turn = []

    def _pose_mask(self, angle, width, length):
        grid = self.grid
        sine, cosine = math.sin(angle), math.cos(angle)
        half = grid.cell * .5
        # Separating axes of a square map cell and an oriented vehicle rectangle.
        pad = half * (abs(cosine) + abs(sine))
        columns = math.floor((abs(cosine) * width + abs(sine) * length + half) / grid.cell)
        rows = math.floor((abs(sine) * width + abs(cosine) * length + half) / grid.cell)
        mask = grid.free.copy()
        for dz in range(-rows, rows + 1):
            for dx in range(-columns, columns + 1):
                x, z = dx * grid.cell, dz * grid.cell
                if abs(cosine*x - sine*z) <= width + pad and abs(sine*x + cosine*z) <= length + pad:
                    mask &= np.roll(grid.free, (-dz, -dx), (0, 1))
        # The source raster excludes an unbroken edge of cells around the map.
        return mask.ravel()

    def build(self, width, length, slope):
        # Each pose sample encloses the moving corners until the next 11.25° sample.
        arc_pad = math.hypot(width, length) * math.sin(math.radians(5.625))
        for axis in range(4):
            self.free.append(self._pose_mask(axis * math.pi / 4, width, length))
            turn = self.free[-1].copy()
            for sample in range(5):
                angle = (axis + sample / 4) * math.pi / 4
                turn &= self._pose_mask(angle, width + arc_pad, length + arc_pad)
                yield
            self.turn.append(turn)
        self.free *= 2
        self.turn *= 2
        self.edges = self.grid.geometry._edge_masks(np.arange(self.size), self.grid.free.ravel(), slope)
        self.field = np.full((8, self.size), -1, np.int16)
        frontier = []
        for heading in range(8):
            nodes = np.flatnonzero(self.free[heading] & self.grid.inside)
            self.field[heading, nodes] = 0
            frontier.append(nodes)
        for level in range(1, MAX_ROUTE_ACTIONS + 1):
            if not any(len(nodes) for nodes in frontier):
                break
            following = [[] for _ in range(8)]

            def add(heading, nodes):
                unseen = nodes[self.field[heading, nodes] < 0]
                if len(unseen):
                    self.field[heading, unseen] = level
                    following[heading].append(unseen)

            for heading, nodes in enumerate(frontier):
                if not len(nodes):
                    continue
                dx, dz = DIRECTIONS[heading]
                bit = Navigation._DIRECTION_BITS[dx, dz]
                previous = nodes - dz*self.grid.nx - dx
                previous = previous[(previous >= 0) & (previous < self.size)]
                add(heading, previous[self.free[heading][previous] & ((self.edges[previous] & bit) != 0)])
                left, right = (heading - 1) % 8, (heading + 1) % 8
                add(right, nodes[self.turn[heading][nodes]])
                add(left, nodes[self.turn[left][nodes]])
            frontier = [np.concatenate(parts) if parts else () for parts in following]
            if level % 8 == 0:
                yield

    def route(self, position, yaw):
        geometry = self.grid.geometry
        node = geometry.node(position)
        heading = round(yaw / (math.pi / 4)) % 8
        if node is None or self.field[heading, node] < 0:
            return ()
        path = [(geometry.point(node), heading)]
        for level in range(int(self.field[heading, node]), 0, -1):
            dx, dz = DIRECTIONS[heading]
            next_node = node + dz*self.grid.nx + dx
            left, right = (heading - 1) % 8, (heading + 1) % 8
            if self.edges[node] & Navigation._DIRECTION_BITS[dx, dz] and self.field[heading, next_node] == level - 1:
                node = next_node
            elif self.turn[heading][node] and self.field[right, node] == level - 1:
                heading = right
            elif self.turn[left][node] and self.field[left, node] == level - 1:
                heading = left
            else:
                raise RuntimeError('Capture route has no valid successor')
            path.append((geometry.point(node), heading))
        return tuple(path)


@dataclass
class _Volunteer:
    path: tuple
    delay: float
    index: int = 0
    next_join: float = 0.
    join: int | None = None


class CaptureCorridors:
    """Build paths during arena loading. Only the elected paths survive into play."""

    def __init__(self):
        self.volunteers = {}

    def prepare(self, director, nav, teams, stats, *, exclude=()):
        arena = director.arena
        if arena.battle_mode != 'encounter' or arena.base_capture is None:
            return
        entities = [e for e in arena.training_bots if e not in exclude and arena.vehicles[e].team in teams]
        if not entities:
            return
        grid = yield from _MapGrid.build(arena.world, nav, arena.base_capture.point, entities)
        groups = {}
        for entity in entities:
            # Stock traffic footprints include a 30 cm cushion around the actual chassis.
            width, length = nav.footprints[entity]
            key = width - .3, length - .3, arena.world.assets_for(entity).max_slope * .85
            groups.setdefault(key, []).append(entity)
        candidates = {team: [] for team in teams}
        for index, ((width, length, slope), actors) in enumerate(groups.items()):
            if index >= MAX_PROFILES:
                for entity in actors:
                    stats[arena.vehicles[entity].team]['corridor_profile_limit'] += 1
                continue
            field = _HeadingField(grid)
            yield from field.build(width, length, slope)
            for entity in actors:
                vehicle = arena.vehicles[entity]
                path = field.route(vehicle.pose.position, vehicle.pose.yaw)
                counts = stats[vehicle.team]
                counts['corridor_checked'] += 1
                if path:
                    travel = sum(first[0] != second[0] for first, second in zip(path, path[1:]))
                    candidates[vehicle.team].append((travel, entity, path))
                    counts['corridor_complete_routes'] += 1
                else:
                    counts['corridor_no_route'] += 1
            del field
            yield
        for team, options in candidates.items():
            for rank, (_, entity, path) in enumerate(sorted(options)[:2]):
                self.volunteers[entity] = _Volunteer(path, rank * 6.)
                stats[team]['corridor_volunteers'] += 1

    @staticmethod
    def _join_clear(director, bot, goal):
        start = bot.pose.position
        dx, dz = goal[0] - start[0], goal[2] - start[2]
        length = math.hypot(dx, dz)
        if length < .65:
            return True
        width = director.navigation.footprints[bot.entity_id][0] - .2
        nx, nz = dz / length, -dx / length
        starts, ends = [], []
        for off in (-width, 0., width):
            for height in (.65, 1.3):
                starts.append((start[0] + off*nx, start[1] + height, start[2] + off*nz))
                ends.append((goal[0] + off*nx, goal[1] + height, goal[2] + off*nz))
        return all(hit[0] < 0 or hit[2] > .995 for hit in director.arena.world._static_rays(starts, ends))

    def _course(self, director, bot, state, now, counts):
        path, index = state.path, state.index
        pos = bot.pose.position
        nearby = range(max(0, index - 3), min(index + 10, len(path)))
        closest = min(nearby, key=lambda j: (_distance(pos, path[j][0]), -j))
        if _distance(pos, path[closest][0]) < 3.2:
            index = max(index, closest)
        if _distance(pos, path[index][0]) > 5.5:
            if now >= state.next_join:
                state.next_join = now + .8
                nearby = range(max(0, index - 15), min(index + 28, len(path)))
                options = sorted((_distance(pos, path[j][0]), j) for j in nearby)
                state.join = next((j for distance, j in options[:4] if distance <= 12. and
                                   self._join_clear(director, bot, path[j][0])), None)
            if state.join is None:
                counts['corridor_join_unavailable'] += 1
                return None
            counts['corridor_join'] += 1
            goal = path[state.join][0]
            return goal, math.atan2(goal[0] - pos[0], goal[2] - pos[2]), 2.8, False
        state.index = index
        while index + 1 < len(path) and path[index + 1][0] == path[index][0]:
            index += 1
        end = index
        start, heading = path[index]
        while (end + 1 < len(path) and path[end + 1][1] == heading
               and _distance(start, path[end + 1][0]) < 5.5):
            end += 1
        if end == index and index + 1 < len(path):
            end += 1
        goal = path[end][0]
        length = _distance(pos, goal)
        if length < 1.2 and end < len(path) - 1:
            state.index = end
            following = next((j for j in range(end + 1, min(len(path), end + 6))
                              if path[j][0] != path[end][0]), None)
            if following is not None:
                goal, heading = path[following]
                length = _distance(pos, goal)
        angle = math.atan2(goal[0] - pos[0], goal[2] - pos[2]) if length >= .35 else heading * math.pi / 4
        return goal, angle, min(6., max(1.4, .9*length)), True

    def controls(self, director, bot, ai, now, counts):
        state = self.volunteers.get(bot.entity_id)
        if state is None or ai.order_kind != 'capture' or ai.recovery_replan or (
                ai.passing is not None and now < ai.passing_until):
            return None
        if director.arena.base_capture.point.contains(bot.pose.position):
            counts['corridor_inside'] += 1
            return None
        if now - director.arena.started < state.delay:
            counts['corridor_departure_wait'] += 1
            return bot.pose.position, 0
        course = self._course(director, bot, state, now, counts)
        if course is None:
            return None
        goal, angle, limit, on_route = course
        error = (angle - bot.pose.yaw + math.pi) % math.tau - math.pi
        flags = ai.RIGHT if error > .045 else ai.LEFT if error < -.045 else 0
        if abs(error) < .23 and bot.speed < limit:
            flags |= ai.FORWARD
        counts['corridor_pivot' if on_route and abs(error) > .25 else 'corridor_drive'] += 1
        return goal, flags
