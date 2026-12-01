"""Check one headless Blitz seat's movement authority on three identical short openings."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .bot_elo_matches import PolicySpec, run_game
from .neural_tank_policy import FAST_HEADS
from .neural_tank_rooms import RoomActor, digest, garage, load_policy
from .resource_source import resolve_resource_root
from .sim_native import runtime_status


BRANCH_TICK = 60
END_TICK = 240
DECISION_TICKS = 6
DRIVE = FAST_HEADS.index('drive')


def _hash(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


class _EndPrefix(Exception):
    """Stop at the same pre-input physics boundary in all three games."""


def _prefix(game, case, policy, cards, tape=None, *, change_drive=False):
    result = dict(tape=[], flags=[], states=[])

    class ProbeActor(RoomActor):
        start = None

        def tick(self, controls, now):
            arena = self.arena
            if self.start is None:
                self.start = arena.step_count
            elapsed = arena.step_count - self.start
            if elapsed % DECISION_TICKS == 0:
                # These are observer measurements only; they never enter the model.
                rows = []
                for entity in sorted(arena.spawn_slots, key=arena.spawn_slots.get):
                    v = arena.vehicles[entity]
                    rows.append([*v.pose.position, v.pose.yaw, v.pose.pitch, v.pose.roll,
                                 v.speed, int(v.flags), v.health])
                result['states'].append(rows)
            if elapsed == END_TICK:
                native = runtime_status(arena.world, arena.drive_workers)
                result.update(physics=native['ground_physics'], native_steps=native['native_physics_steps'],
                              decision_counts=dict(self.stats), execution=controls.activity())
                raise _EndPrefix

            def record(actions):
                # Apply through the ordinary adapter to its single attached seat.
                # All other rows are ignored by that adapter.
                controls.apply(actions)
                result['tape'].append(np.asarray(actions[0], dtype=int).tolist())
                tank = arena.vehicles[controls.entity_ids[0]]
                result['flags'].append(int(arena._active_control_flags(tank, now)))

            if tape is None:
                # Run the production RoomActor, including every non-decision observation.
                class Sink:
                    entity_ids = controls.entity_ids
                    apply = staticmethod(record)
                super().tick(Sink, now)
            elif elapsed % DECISION_TICKS == 0:
                row = np.asarray(tape[elapsed // DECISION_TICKS], dtype=np.int64).copy()
                if change_drive and elapsed >= BRANCH_TICK:
                    row[DRIVE] = 0 if row[DRIVE] == 2 else 2
                record(np.broadcast_to(row, (7, len(FAST_HEADS))))

    def start(director, entries):
        seats = sorted(director.arena.spawn_slots.values())
        if seats != [(team, slot) for team in (1, 2) for slot in range(7)]:
            raise ValueError('Expected a complete, ordered 14-seat opening')
        actor = ProbeActor(director, 1, policy, cards, slots=(0,))
        entity = actor.controls.entity_ids[0]
        if (director.arena.spawn_slots[entity] != (1, 0) or director.direct_control_entities != {entity}
                or len(director.arena.players) != 1 or len(director.arena.training_bots) != 14):
            raise ValueError('Expected one player-controlled seat and thirteen stock controllers')
        result['entry'] = _hash(entries)

    try:
        run_game(game, case['map'], case['seed'], case['lineup'], 1, PolicySpec('stock'),
                 PolicySpec('stock'), on_start=start)
    except _EndPrefix:
        if (result['physics'] != 'native' or result['native_steps'] <= 0
                or len(result['tape']) != END_TICK // DECISION_TICKS):
            raise RuntimeError('Incomplete native prefix')
        return result
    raise RuntimeError('Room finished before its four-second observation')


def run(game, model, *, map_key='fort', seed=106113, lineup=0):
    game = resolve_resource_root(game)
    torch.set_num_threads(1)
    cards = garage(game)
    model_hash = digest(model)
    policy = load_policy(str(model), model_hash, cards.sha256)
    case = dict(map=map_key, seed=seed, lineup=lineup)
    live = _prefix(game, case, policy, cards)
    replay = _prefix(game, case, policy, cards, live['tape'])
    other = _prefix(game, case, policy, cards, live['tape'], change_drive=True)
    a, repeat, b = (np.asarray(r['states'], dtype=np.float64) for r in (live, replay, other))
    a_tape, b_tape = (np.asarray(r['tape']) for r in (live, other))
    begin = BRANCH_TICK // DECISION_TICKS
    expected = np.zeros_like(a_tape, dtype=bool)
    expected[begin:, DRIVE] = True
    repeat_error = np.linalg.norm(a[:, :, :3] - repeat[:, :, :3], axis=2)
    differences = np.linalg.norm(a[:, :, :3] - b[:, :, :3], axis=2)
    checks = dict(
        matching_entries=live['entry'] == replay['entry'] == other['entry'],
        reference_actions_reproduced=live['tape'] == replay['tape'],
        reference_flags_reproduced=live['flags'] == replay['flags'],
        exact_reference_state_repeat=np.array_equal(a, repeat),
        same_pre_intervention_state=np.array_equal(a[:begin+1], b[:begin+1]),
        exactly_one_drive_channel_changed=np.array_equal(a_tape != b_tape, expected),
        first_changed_native_drive_flags=live['flags'][begin] != other['flags'][begin],
        measurable_pose_change=bool(differences[-1, 0] > max(.01, 10 * repeat_error.max())),
    )
    source = Path(__file__).parent
    files = ('neural_tank_room_probe', 'neural_tank_rooms', 'neural_tank_controls', 'neural_tank_room_view',
             'neural_tank_policy', 'bot_elo_matches', 'bot_policy_evaluation', 'bot_ai', 'arena')
    return dict(format='solbreaker-headless-one-seat-drive-proof-v1', passed=all(checks.values()),
                case=case, selected_side=1, selected_slot=0, other_stock_controllers=13,
                simulated_seconds=4, native_hz=60, fast_hz=10, slow_hz=1, actual_rgb_frames=0,
                branch_at_seconds=1, model_sha256=model_hash, card_schema_sha256=cards.sha256,
                sources={f:digest(source/(f+'.py')) for f in files}, entry_sha256=live['entry'],
                checks=checks, head_order=list(FAST_HEADS), selected_tape=live['tape'],
                intervention='From 1 s, select reverse for a forward proposal and forward otherwise.',
                max_repeat_position_error_m=float(repeat_error.max()),
                selected_final_pose_separation_m=float(differences[-1, 0]),
                other_seats_max_pose_separation_m=float(differences[:, 1:].max()),
                first_changed_effective_flags=[live['flags'][begin], other['flags'][begin]],
                final_xyz=[a[-1, 0, :3].tolist(), b[-1, 0, :3].tolist()],
                arms={k:dict(native_steps=r['native_steps'], states_sha256=_hash(r['states']),
                             commands_sha256=_hash(r['tape']), flags_sha256=_hash(r['flags']),
                             execution=r['execution']) for k, r in
                      (('actor',live), ('same_tape',replay), ('changed_drive',other))},
                production_actor_counts=live['decision_counts'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.resolve().is_relative_to(resolve_resource_root(args.game).resolve()):
        parser.error('Choose a new receipt path outside the game resources')
    report = run(args.game, args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write('\n')
    print(json.dumps(dict(passed=report['passed'], checks=report['checks'],
                          separation_m=report['selected_final_pose_separation_m'])))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
