"""Learn Encounter minimap routes from vehicles that completed a native capture."""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
import math

from .bot_elo_matches import PolicySpec, run_game
from .bot_elo_series import plan_openings
from .connection import atomic_write


class CaptureSamples:
    def __init__(self):
        self.tracks = defaultdict(list)
        self.point = None
        self.arrivals = {}

    def members(self, arena, elapsed):
        seats = (arena.spawn_slots[eid] for eid in arena.base_capture.members)
        self.arrivals = {seat: self.arrivals.get(seat, elapsed) for seat in seats}

    def sample(self, arena, elapsed):
        flag = arena.base_capture.point
        if self.point is None:
            self.point = [*flag.position, flag.radius]
        for eid, seat in arena.spawn_slots.items():
            tank = arena.vehicles[eid]
            if tank.alive:
                pos = tank.pose.position
                self.tracks[seat].append((elapsed, tuple(round(x, 2) for x in pos), flag.contains(pos)))

    def demonstration(self, result):
        native = result['native']
        if native['finish_reason'] != 'capture':
            return None
        team = native['winner']
        paths = []
        for slot, tank in enumerate(native['slots'][str(team)]):
            seat = (team, slot)
            samples = self.tracks[seat]
            entered = self.arrivals.get(seat)
            if entered is None or not tank['survived'] or not samples or not samples[-1][2]:
                continue
            held = round(samples[-1][0] - entered, 9)
            if held < 12.:
                continue
            path = []
            for elapsed, pos, inside in samples:
                if not path or math.dist(path[-1], pos) >= 1.:
                    path.append(pos)
                if elapsed >= entered and inside:
                    break
            # Crossing the boundary can take less than one metre. Preserve
            # the settled endpoint even when it falls inside the spacing rule.
            terminal = samples[-1][1]
            if path[-1] != terminal:
                path.append(terminal)
            if len(path) >= 4:
                paths.append(dict(slot=slot, vehicle=tank['vehicle'], arrival=entered,
                                  held_seconds=held, path=path))
        if paths:
            return dict(map=result['map'], side=team, point=self.point, paths=paths)
        return None


def _record(case, *, game, teacher):
    recorder = CaptureSamples()
    result = run_game(game, case['map'], case['seed'], case['lineup'], case['candidate_side'], teacher,
                      PolicySpec('stock'), on_minimap_sample=recorder.sample, on_capture_members=recorder.members)
    native = result['native']
    return native['finish_reason'], native['seconds'], recorder.demonstration(result)


def train_routes(args):
    from .bot_capture_memory import CaptureRoutePolicy
    from .bot_position_policy import PositionPolicy
    from .bot_stream_battles import _isolated_map
    from .bot_training_cli import _check_outputs
    from .resource_source import resolve_resource_root

    _check_outputs([args.output], [args.position_policy])
    if args.seed < 0 or not 1 <= args.workers <= 16:
        raise ValueError('Supply a nonnegative seed and one to sixteen workers')
    blocks = len(args.maps) if args.blocks is None else args.blocks
    cases = plan_openings(args.maps, args.seed, blocks)
    position = PositionPolicy.load(args.position_policy) if args.position_policy else None
    one_game = partial(_record, game=resolve_resource_root(args.game),
                       teacher=PolicySpec('teacher', position, args.bot_match_strategy))
    rows = (map(one_game, cases) if args.workers == 1 else
            _isolated_map(one_game, cases, min(len(cases), args.workers)))
    reasons = Counter()
    fastest = {}
    for reason, seconds, demonstration in rows:
        reasons[reason] += 1
        if demonstration:
            key = demonstration['map'], demonstration['side']
            if key not in fastest or seconds < fastest[key][0]:
                fastest[key] = seconds, demonstration
    if not fastest:
        raise ValueError('No winning vehicle demonstrated a complete capture route on these openings')
    examples = [fastest[k][1] for k in sorted(fastest)]
    model = CaptureRoutePolicy.from_demonstrations(examples).to_bytes()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(args.output, model)
    return dict(games=len(cases), outcomes=dict(reasons), map_sides=len(examples),
                paths=sum(len(d['paths']) for d in examples), model_sha256=sha256(model).hexdigest(),
                output=str(args.output))
