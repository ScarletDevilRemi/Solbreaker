"""Goal driving: "move to map cell" decisions turned into control flags.

The ``goal`` head picks one of ``GOAL_SIZE`` options about once a second:

* ``0 .. 1023``  a cell of the 32 x 32 whole-map raster the policy already observes
                 (``ClientView`` ``map``; same grid points and rounding, so goal ``i*32+j``
                 is raster pixel ``(i, j)``);
* ``GOAL_HOLD``  stop and hold position;
* ``GOAL_FREE``  free drive: the per-step ``drive`` head is used as before.

``GoalDriver`` keeps a decision for ``DECISION_STEPS`` steps (1 s at 10 Hz) unless it is
interrupted: the tank arrived, the goal is unreachable, the tank got stuck, or it took
damage. In between, new ``goal`` values are ignored. Each step it turns the goal
into control flags (forward / left / right, reverse only to get unstuck) that the
environment sends through the client control RPC like any other drive input.

Planning uses only client-local map data: ``MapRaster`` (built from the installed map
files: terrain, static collision cover and water) and the map bounds; the tank's own
pose is what the client knows of itself. No server navigation, no other tank's state.

``teacher_goal_labels`` turns recorded teacher windows into goal labels: the cell of
the teacher's position ``LABEL_HORIZON`` steps (1.5 s) later, pushed out to at least
``MIN_LEAD`` metres along the direction it moved, or ``GOAL_HOLD`` if it moved less than
``HOLD_METRES``.
"""
from __future__ import annotations

from collections import OrderedDict
import heapq
import json
import math
from pathlib import Path

import numpy as np

from .client_view import MAP_CELLS
from .env import FORWARD, BACKWARD, LEFT, RIGHT

GOAL_CELLS = MAP_CELLS
GOAL_HOLD = GOAL_CELLS * GOAL_CELLS
GOAL_FREE = GOAL_HOLD + 1
GOAL_SIZE = GOAL_FREE + 1
DECISION_STEPS = 10
STEP_SECONDS = .1

NAV_CELL = 4.                # m: planning grid (2 x 2 raster cells)
NAV_BLOCKED_FRACTION = .5    # a nav cell is blocked if at least this much of it is
WALL_COST = 1.5              # cost multiplier next to blocked cells (keeps routes off walls)
LOOKAHEAD = 12.              # m along the route for the steering waypoint
ARRIVE = 8.                  # m of route left counts as arrived
FORWARD_ANGLE = .85          # rad: drive forward only when the heading error is below this
TURN_DEADZONE = .08          # rad
STUCK_SECONDS = 2.
STUCK_METRES = 1.
STUCK_YAW = .15             # rad
REVERSE_SECONDS = 1.
MAX_FIELDS = 256             # cached distance fields per map
DETOUR_AHEAD = 4.            # m ahead of a stuck hull that is marked blocked for the current goal
MAX_AVOID = 81

LABEL_HORIZON = 15           # steps (1.5 s)
LABEL_MIN_HORIZON = 10       # steps: shorter look-ahead allowed at the end of a window
HOLD_METRES = 2.
MIN_LEAD = 24.               # m: goal point at least this far along the direction of travel


def wrap(angle):
    return (angle + math.pi) % math.tau - math.pi


# -- the goal grid (same convention as ClientView._map_cell) --------------------
def cell_of(x, z, bounds):
    x0, z0, x1, z1 = bounds
    i = int((z - z0) / (z1 - z0) * (GOAL_CELLS - 1) + .5)
    j = int((x - x0) / (x1 - x0) * (GOAL_CELLS - 1) + .5)
    return min(max(i, 0), GOAL_CELLS - 1), min(max(j, 0), GOAL_CELLS - 1)


def goal_of(x, z, bounds):
    i, j = cell_of(x, z, bounds)
    return i * GOAL_CELLS + j


def goal_point(goal, bounds):
    """World (x, z) of a cell goal's grid point."""
    x0, z0, x1, z1 = bounds
    i, j = divmod(int(goal), GOAL_CELLS)
    return x0 + j / (GOAL_CELLS - 1) * (x1 - x0), z0 + i / (GOAL_CELLS - 1) * (z1 - z0)


# -- planning on client-local map layers ----------------------------------------
class GoalPlanner:
    """Distance fields to goal cells over a 4 m grid derived from ``MapRaster.blocked``."""

    NEIGHBOURS = ((1, 0, 1.), (0, 1, 1.), (-1, 0, 1.), (0, -1, 1.),
                  (1, 1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2)), (1, -1, math.sqrt(2)))

    def __init__(self, blocked, x0, z0, fine_cell, cell=NAV_CELL):
        """``blocked`` (nz, nx) at ``fine_cell`` metres with origin (x0, z0)."""
        blocked = np.asarray(blocked, bool)
        k = max(1, int(round(cell / fine_cell)))
        nz, nx = blocked.shape[0] // k, blocked.shape[1] // k
        coarse = blocked[:nz * k, :nx * k].reshape(nz, k, nx, k).mean((1, 3))
        self.blocked = coarse >= NAV_BLOCKED_FRACTION
        self.blocked[0, :] = self.blocked[-1, :] = self.blocked[:, 0] = self.blocked[:, -1] = True
        self.x0, self.z0, self.cell, self.nz, self.nx = x0, z0, fine_cell * k, nz, nx
        near = np.zeros_like(self.blocked)
        for dz in (-1, 0, 1):
            for dx in (-1, 0, 1):
                near |= np.roll(np.roll(self.blocked, dz, 0), dx, 1)
        self.cost = np.where(near & ~self.blocked, WALL_COST, 1.).astype(np.float32)
        self._fields = OrderedDict()

    @classmethod
    def from_raster(cls, raster):
        planner = getattr(raster, '_goal_planner', None)
        if planner is None:
            from .map_raster import CELL
            planner = cls(raster.layers['blocked'] > .5, raster.x0, raster.z0, CELL)
            raster._goal_planner = planner
        return planner

    def node(self, x, z):
        i = int((z - self.z0) // self.cell)
        j = int((x - self.x0) // self.cell)
        return min(max(i, 0), self.nz - 1), min(max(j, 0), self.nx - 1)

    def centre(self, i, j):
        return self.x0 + (j + .5) * self.cell, self.z0 + (i + .5) * self.cell

    def nearest_free(self, i, j, rings=6):
        if not self.blocked[i, j]:
            return i, j
        best = None
        for r in range(1, rings + 1):
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    if max(abs(di), abs(dj)) != r:
                        continue
                    a, b = i + di, j + dj
                    if 0 <= a < self.nz and 0 <= b < self.nx and not self.blocked[a, b]:
                        d = di * di + dj * dj
                        if best is None or d < best[0]:
                            best = (d, a, b)
            if best is not None:
                return best[1], best[2]
        return None

    def field(self, x, z, avoid=()):
        """Route distance (m) from every nav cell to the free cell nearest (x, z); None if
        there is none nearby. ``avoid``: extra (i, j) cells treated as blocked (a driver's
        own detours; such fields are not cached)."""
        start = self.nearest_free(*self.node(x, z))
        if start is None:
            return None
        key = (start, frozenset(avoid))
        if key in self._fields:
            self._fields.move_to_end(key)
            return self._fields[key]
        nz, nx = self.nz, self.nx
        dist = np.full(nz * nx, np.inf)
        blocked = self.blocked.ravel().tolist()
        for i, j in avoid:
            if (i, j) != start and 0 <= i < nz and 0 <= j < nx:
                blocked[i * nx + j] = True
        cost = self.cost.ravel().tolist()
        s = start[0] * nx + start[1]
        dist[s] = 0.
        d = dist.tolist()
        heap = [(0., s)]
        steps = [(di * nx + dj, di, dj, w * self.cell) for dj, di, w in self.NEIGHBOURS]
        while heap:
            du, u = heapq.heappop(heap)
            if du > d[u]:
                continue
            ui, uj = divmod(u, nx)
            for off, di, dj, w in steps:
                vi, vj = ui + di, uj + dj
                if not (0 <= vi < nz and 0 <= vj < nx):
                    continue
                v = u + off
                if blocked[v]:
                    continue
                if di and dj and (blocked[u + di * nx] or blocked[u + dj]):
                    continue                      # no corner cutting
                nd = du + w * cost[v]
                if nd < d[v]:
                    d[v] = nd
                    heapq.heappush(heap, (nd, v))
        field = np.asarray(d, np.float32).reshape(nz, nx)
        self._fields[key] = field
        if len(self._fields) > MAX_FIELDS:
            self._fields.popitem(last=False)
        return field

    def waypoint(self, field, x, z, lookahead=LOOKAHEAD):
        """Point ``lookahead`` m down the distance field from (x, z) and the route distance
        left; None if (x, z) cannot reach the goal."""
        here = self.nearest_free(*self.node(x, z), rings=3)
        if here is None or not math.isfinite(field[here]):
            return None
        remaining = float(field[here])
        i, j = here
        travelled = 0.
        while travelled < lookahead and field[i, j] > 0:
            best = None
            for dj, di, w in self.NEIGHBOURS:
                a, b = i + di, j + dj
                if 0 <= a < self.nz and 0 <= b < self.nx and field[a, b] < field[i, j]:
                    if best is None or field[a, b] < best[0]:
                        best = (field[a, b], a, b, w)
            if best is None:
                break
            _, i, j, w = best
            travelled += w * self.cell
        wx, wz = self.centre(i, j)
        return wx, wz, remaining


# -- per-seat execution --------------------------------------------------------
class GoalDriver:
    """Holds one seat's goal decision and turns it into control flags each step."""

    def __init__(self, planner, bounds, decision_steps=DECISION_STEPS):
        self.planner, self.bounds, self.decision_steps = planner, tuple(bounds), decision_steps
        self.goal = GOAL_FREE
        self.decided_at = None
        self.interrupt = None
        self.field = None
        self.avoid = set()               # nav cells this driver got stuck on (detours)
        self.health = None
        self.check = None                # (step, x, z, yaw) while driving
        self.reverse_until = -1
        self.reverse_turn = 0
        self.stats = dict(decisions=0, arrived=0, unreachable=0, stuck=0, damaged=0)

    def due(self, step):
        return self.decided_at is None or self.interrupt is not None or step - self.decided_at >= self.decision_steps

    def decide(self, goal, step, health=None):
        goal = int(goal)
        if not 0 <= goal < GOAL_SIZE:
            raise ValueError(f'goal {goal} out of range')
        same = goal == self.goal and self.decided_at is not None
        self.goal, self.decided_at, self.interrupt = goal, step, None
        self.health = health
        self.stats['decisions'] += 1
        # Repeating a goal keeps its route, detours and stuck check: they follow the tank,
        # not the decision (a blocked tank re-sent the same goal must still be detected).
        if same:
            if goal < GOAL_HOLD and self.field is None:
                self._interrupt('unreachable')
            return
        self.field = None
        self.avoid = set()
        if goal < GOAL_HOLD:
            self.field = self.planner.field(*goal_point(goal, self.bounds))
            if self.field is None:
                self._interrupt('unreachable')

    def _interrupt(self, reason):
        if self.interrupt is None:
            self.interrupt = reason
            self.stats[reason] += 1

    def flags(self, step, x, z, yaw, health=None, free_flags=0):
        """Control flags for this step. ``x, z, yaw, health``: the tank's own pose and health."""
        if health is not None and self.health is not None and health < self.health:
            self._interrupt('damaged')
        self.health = health
        if self.goal == GOAL_FREE:
            return free_flags
        if self.goal == GOAL_HOLD or self.field is None:
            return 0
        if step < self.reverse_until:
            return BACKWARD | self.reverse_turn
        route = self.planner.waypoint(self.field, x, z)
        if route is None and self.avoid:
            self.avoid = set()
            self.field = self.planner.field(*goal_point(self.goal, self.bounds))
            route = self.planner.waypoint(self.field, x, z) if self.field is not None else None
        if route is None:
            self._interrupt('unreachable')
            return 0
        wx, wz, remaining = route
        if remaining <= ARRIVE:
            self._interrupt('arrived')
            self.check = None
            return 0
        error = wrap(math.atan2(wx - x, wz - z) - yaw)
        turn = RIGHT if error > TURN_DEADZONE else LEFT if error < -TURN_DEADZONE else 0
        flags = turn | (FORWARD if abs(error) < FORWARD_ANGLE else 0)
        if not flags:
            self.check = None
            return flags
        # Stuck: neither moved nor turned while commanded to (pushing a wall, or a pivot
        # blocked by cover).
        if self.check is None:
            self.check = (step, x, z, yaw)
        elif (step - self.check[0]) * STEP_SECONDS >= STUCK_SECONDS:
            if (math.hypot(x - self.check[1], z - self.check[2]) < STUCK_METRES
                    and abs(wrap(yaw - self.check[3])) < STUCK_YAW):
                self.reverse_until = step + int(round(REVERSE_SECONDS / STEP_SECONDS))
                self.reverse_turn = turn
                self.check = None
                self._interrupt('stuck')
                self._detour(x, z, yaw)
                return BACKWARD | turn
            self.check = (step, x, z, yaw)
        return flags


    def _detour(self, x, z, yaw):
        """Treat the cells just ahead of a stuck hull as blocked for this goal (an obstacle
        the static raster does not show: a small prop, a slope, a parked tank)."""
        if self.goal >= GOAL_HOLD:
            return
        ahead = x + math.sin(yaw) * DETOUR_AHEAD, z + math.cos(yaw) * DETOUR_AHEAD
        i, j = self.planner.node(*ahead)
        here = self.planner.node(x, z)
        if len(self.avoid) >= MAX_AVOID:
            self.avoid.clear()
        point = goal_point(self.goal, self.bounds)
        # Widest detour first; one that would cut the tank off from the goal is dropped.
        for cells in ([(i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)], [(i, j)], []):
            avoid = (self.avoid | set(cells)) - {here} if cells else set()
            field = self.planner.field(*point, avoid=avoid)
            if field is not None and self.planner.waypoint(field, x, z) is not None:
                self.field, self.avoid = field, avoid
                return


# -- teacher labels ------------------------------------------------------------
def teacher_goal_labels(own, seat, window, step, bounds, *, horizon=LABEL_HORIZON,
                        min_horizon=LABEL_MIN_HORIZON, skip_seats=()):
    """Goal labels (int16, -1 = none) for teacher rows.

    ``own`` (N, 52) observation rows (alive flag at 0, map-normalised x, z at 2, 3);
    ``seat``/``window``/``step`` their metadata. Rows of ``skip_seats`` (seat indices driven
    by a learner, not the teacher) get -1.
    """
    x0, z0, x1, z1 = bounds
    own = np.asarray(own, np.float64)
    alive = own[:, 0] > .5
    xs = x0 + own[:, 2] * (x1 - x0)
    zs = z0 + own[:, 3] * (z1 - z0)
    labels = np.full(len(own), -1, np.int16)
    skip = np.isin(np.asarray(seat), list(skip_seats)) if len(skip_seats) else np.zeros(len(own), bool)
    order = np.lexsort((np.asarray(step), np.asarray(window)))
    w, s = np.asarray(window)[order], np.asarray(step)[order]
    starts = np.r_[0, np.flatnonzero(np.diff(w)) + 1]
    ends = np.r_[starts[1:], len(order)]
    for a, b in zip(starts, ends):
        rows, steps = order[a:b], s[a:b]
        index = {int(t): r for t, r in zip(steps, rows)}
        last = int(steps[-1])
        for t, r in zip(steps, rows):
            t = int(t)
            if skip[r] or not alive[r]:
                continue
            ahead = min(t + horizon, last)
            if ahead - t < min_horizon or ahead not in index or not alive[index[ahead]]:
                continue
            f = index[ahead]
            dx, dz = xs[f] - xs[r], zs[f] - zs[r]
            moved = math.hypot(dx, dz)
            if moved < HOLD_METRES:
                labels[r] = GOAL_HOLD
                continue
            scale = max(1., MIN_LEAD / moved)
            gx = min(max(xs[r] + dx * scale, x0), x1)
            gz = min(max(zs[r] + dz * scale, z0), z1)
            labels[r] = goal_of(gx, gz, bounds)
    return labels


def label_game_file(path, bounds):
    """Goal labels for one teacher ``.npz`` (rows in file order) and a small summary."""
    with np.load(path) as z:
        summary = json.loads(bytes(z['summary']).decode())
        seat = z['meta_seat']
        # DAgger files record only learner seats: their motion is the learner's, not the teacher's.
        skip = sorted(set(seat.tolist())) if summary.get('learner_seats') else ()
        labels = teacher_goal_labels(z['own'], seat, z['meta_window'], z['meta_step'], bounds, skip_seats=skip)
    return labels, summary


def main(argv=None):
    import argparse
    from collections import Counter
    from ..map_catalog import load_map_spec
    p = argparse.ArgumentParser(description='Write goal-head labels for teacher demonstration files.')
    p.add_argument('--game', required=True)
    p.add_argument('--out', required=True, help='directory; writes <out>/<source dir>/<game>.npy')
    p.add_argument('sources', nargs='+', help='teacher directories of per-game .npz files')
    args = p.parse_args(argv)
    bounds_of, report = {}, {}
    for source in map(Path, args.sources):
        out = Path(args.out) / source.name
        out.mkdir(parents=True, exist_ok=True)
        counts = Counter()
        lead = []
        for path in sorted(source.glob('*.npz')):
            map_key = path.stem.rsplit('-', 1)[0]
            if map_key not in bounds_of:
                bounds_of[map_key] = tuple(load_map_spec(args.game, map_key).bounds)
            labels, _ = label_game_file(path, bounds_of[map_key])
            np.save(out / f'{path.stem}.npy', labels)
            counts['rows'] += len(labels)
            counts['none'] += int((labels < 0).sum())
            counts['hold'] += int((labels == GOAL_HOLD).sum())
            cells = labels[(labels >= 0) & (labels < GOAL_HOLD)]
            counts['cell'] += len(cells)
            counts['games'] += 1
        report[source.name] = dict(counts)
        print(source.name, dict(counts), flush=True)
    (Path(args.out) / 'summary.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
