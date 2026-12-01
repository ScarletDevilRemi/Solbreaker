"""Verify a single learned driving decision against hold during personally visible contact."""
import argparse
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import time
from unittest.mock import patch

import numpy as np


MAP, SEED, SAMPLE_SEED = 'fort', 34764260, 56113
SIDE, LINEUP, CADENCE = 1, 0, 4
RULE = ('At eligible team decision {ordinal} with a personally visible opponent, a sampled non-hold action '
        'and absolute speed exceeding 1 m/s, choose the lowest such living slot. Replace only its '
        'chosen action by hold in the counterfactual arm, then return to the unchanged frozen '
        'policy at the next decision. No PPO update or subsequent intervention.')
SEARCH_RULE = ('Before any of the 14 seats has observed a rival, take the first eligible team decision '
               'at ordinal {ordinal} with a moving, living seat sampling a non-hold action. Change only '
               'the lowest eligible seat to hold for one policy period. Compare movement only before either team sees a rival.')


@dataclass
class Observation:
    prefix: object = field(default_factory=sha256)
    actor_prefix: object = field(default_factory=sha256)
    preceding_ticks: int = 0
    selection: dict = field(default_factory=dict)
    positions: dict = field(default_factory=dict)
    buttons: dict = field(default_factory=dict)
    first_sighting_tick: int | None = None


class ContactPolicy:
    """Return the model's original sample in both arms until the specified single decision."""
    def __init__(self, model, observed, force_hold, decision_ordinal=1, pre_contact=False):
        self.model = model
        self.observed = observed
        self.force_hold = force_hold
        self.remaining = decision_ordinal
        self.pre_contact = pre_contact

    def act(self, obs, mask, memory, rng, deterministic=False, *, alive=None):
        actions, logp, values, hidden = self.model.act(obs, mask, memory, rng, deterministic, alive=alive)
        trace = self.observed
        if not trace.selection:
            for array in (obs, mask, memory, actions, logp, values, hidden):
                trace.actor_prefix.update(array.tobytes())
            visibility = obs[:, 15] > 0
            if self.pre_contact:
                visibility = np.full_like(visibility, trace.first_sighting_tick is None and not visibility.any())
            eligible = np.flatnonzero(alive & visibility & (actions != 0) & (np.abs(obs[:, 2]) > .05))
            if len(eligible):
                self.remaining -= 1
            if len(eligible) and self.remaining == 0:
                slot = int(eligible[0])
                trace.selection = dict(slot=slot, action=int(actions[slot]), legal=np.flatnonzero(mask[slot]).tolist(),
                                       visible=round(float(obs[slot, 15]) * 7), initial_speed=float(obs[slot, 2]) * 20.,
                                       preceding_ticks=trace.preceding_ticks, preceding_game_sha=trace.prefix.hexdigest(),
                                       actor_prefix_sha=trace.actor_prefix.hexdigest())
                if self.force_hold:
                    actions = actions.copy()
                    actions[slot] = 0
        # logp always describes the original sample. Neither arm is used for a PPO update.
        return actions, logp, values, hidden


def _arm(game, model, force_hold, combat_controller, decision_ordinal, pre_contact=False):
    from .arena import Arena
    from .bot_ai import BotDirector
    from .neural_arena import collect_game

    observed = Observation()
    player = ContactPolicy(model, observed, force_hold, decision_ordinal, pre_contact)
    original_step, original_decision = Arena.step, BotDirector._decide
    ticks = round(CADENCE / Arena.STEP)

    def decision(director, tank, ai, now):
        original_decision(director, tank, ai, now)
        if observed.selection and len(observed.positions) < ticks:
            if director.arena.spawn_slots[tank.entity_id] == (SIDE, observed.selection['slot']):
                observed.buttons[director.arena.step_count] = (tank.flags, bool(ai.visible))

    def step(arena, now, **kwargs):
        original_step(arena, now, **kwargs)
        if not arena.started:
            return
        if (pre_contact and observed.first_sighting_tick is None and
                any(ai.visible and arena.vehicles[eid].alive for eid, ai in arena.training_bots.items())):
            observed.first_sighting_tick = arena.step_count
        if not observed.selection:
            for entity, (team, slot) in sorted(arena.spawn_slots.items(), key=lambda item: item[1]):
                tank = arena.vehicles[entity]
                observed.prefix.update(struct.pack('<iiii8d', team, slot, tank.health, tank.flags,
                                       *tank.pose.position, tank.pose.yaw, tank.pose.pitch, tank.pose.roll,
                                       tank.speed, tank.gun.yaw))
            observed.preceding_ticks += 1
        elif len(observed.positions) < ticks:
            seat = (SIDE, observed.selection['slot'])
            entity = next(eid for eid, assigned in arena.spawn_slots.items() if assigned == seat)
            observed.positions[arena.step_count] = tuple(arena.vehicles[entity].pose.position)

    # These observers wrap normal fixed-step functions only in this standalone process.
    with patch.object(Arena, 'step', step), patch.object(BotDirector, '_decide', decision):
        receipt, trajectory = collect_game(game, MAP, SEED, LINEUP, SIDE, player, 'stock',
                                           sample_seed=SAMPLE_SEED, decision_seconds=CADENCE,
                                           combat_controller=combat_controller)
    if not observed.selection:
        raise ValueError('This checkpoint produced no qualifying driving decision in the selected phase')
    if len(observed.positions) != ticks:
        raise ValueError('The room ended before one complete post-intervention interval')
    return receipt, trajectory, observed


def _compare(first, second, pre_contact=False):
    original, a, learned = first
    control, b, hold = second
    selected = learned.selection
    if (original['entry'] != control['entry'] or len(original['entry']) != 14 or selected != hold.selection
            or original['entry_sha256'] != control['entry_sha256']):
        raise ValueError('The two games have different entries, state prefixes or original model samples')
    if learned.positions.keys() != hold.positions.keys() or learned.buttons.keys() != hold.buttons.keys():
        raise ValueError('Post-intervention observations cover different native ticks')

    count = min(len(a['actions']), len(b['actions']))
    changed = np.flatnonzero(np.any(a['actions'][:count] != b['actions'][:count], axis=1))
    if not len(changed):
        raise ValueError('The two games did not receive different actions')
    frame = int(changed[0])
    slot = selected['slot']
    for key in ('obs', 'mask', 'alive', 'logp', 'values'):
        if not np.array_equal(a[key][:frame + 1], b[key][:frame + 1]):
            raise ValueError(f'The two games have different {key} before the intervention')
    different = np.flatnonzero(a['actions'][frame] != b['actions'][frame]).tolist()
    if (different != [slot] or a['actions'][frame, slot] != selected['action']
            or selected['action'] == 0 or b['actions'][frame, slot] != 0):
        raise ValueError('The intervention must replace one original moving action with hold')
    before = min((tick for tick in (learned.first_sighting_tick, hold.first_sighting_tick) if tick is not None),
                 default=math.inf) if pre_contact else math.inf
    diffs = [tick for tick, (flags, seen) in learned.buttons.items()
             if tick < before and seen == (not pre_contact) and hold.buttons[tick][1] == (not pre_contact)
             and flags != hold.buttons[tick][0]]
    comparable = [tick for tick in learned.positions if tick < before]
    if not comparable:
        raise ValueError('The intervention did not precede first sight')
    peak, peak_tick = max((math.dist(learned.positions[tick], hold.positions[tick]), tick) for tick in comparable)
    if not diffs or peak <= .1:
        raise ValueError(f'This interval had {len(diffs)} differing inputs during the selected phase and '
                         f'{peak:.3f} m peak separation. Verification requires both a differing input and over 0.1 m.')
    tick = diffs[0]
    last = max(comparable)
    def result(room):
        return dict(score=room['candidate_score'], ticks=room['native']['ticks'])
    return dict(matched_entry=original['entry_sha256'], starting_seats=len(original['entry']),
                first_intervention=selected, time_seconds=float(frame * CADENCE),
                initial_observations_logp_values_actions_match_through_sample=True,
                learned=selected['action'], counterfactual=0,
                **({'pre_contact_differing_inputs':len(diffs), 'ticks_before_either_team_saw_rival':len(comparable),
                    'first_team_sighting_tick':{'learned':learned.first_sighting_tick, 'hold':hold.first_sighting_tick}}
                   if pre_contact else {'actual_visible_differing_inputs':len(diffs)}),
                first_actual_button_difference=dict(tick=tick, learned=learned.buttons[tick][0], hold=hold.buttons[tick][0]),
                native_ticks_observed_before_next_policy_step=len(learned.positions), peak_tick=peak_tick,
                peak_separation_metres=peak, final_separation_metres=math.dist(learned.positions[last], hold.positions[last]),
                final_xyz=dict(learned=learned.positions[last], hold=hold.positions[last]),
                game_results=dict(learned=result(original), hold=result(control)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        'Runs two serial, seed-matched native 7v7 Fort Despair games on CPU. A checkpoint must issue '
        'a moving action during personal contact for the check to succeed.'))
    parser.add_argument('--game', type=Path, required=True, help='supported macOS .app or Steam depot folder')
    parser.add_argument('--model', type=Path, required=True, help='frozen neural .npz checkpoint')
    parser.add_argument('--output', type=Path, required=True, help='JSON receipt of matched inputs and observed movement')
    parser.add_argument('--combat-controller', choices=('stock', 'supplies'), default='supplies',
                        help='Underlying neural-team combat controller for both arms (default: supplies)')
    parser.add_argument('--decision-ordinal', type=int, default=1,
                        help='One-based qualifying team decision at which to compare the move with hold')
    parser.add_argument('--pre-contact', action='store_true', help='Compare motion before either team sees a rival')
    args = parser.parse_args(argv)
    if args.decision_ordinal < 1:
        parser.error('--decision-ordinal must be positive')
    from .connection import atomic_write
    from .resource_source import resolve_resource_root
    try:
        game = resolve_resource_root(args.game)
        if args.output.resolve() == args.model.resolve() or args.output.resolve().is_relative_to(game.resolve()):
            raise ValueError('Choose a receipt path separate from the model and game resources')
        from .neural_ppo import NeuralPolicy
        import torch
        with args.model.open('rb') as stream:
            raw = stream.read((8 << 20) + 1)
        if len(raw) > 8 << 20:
            raise ValueError('Neural checkpoint exceeds its size limit')
        torch.set_num_threads(1)
        start = time.perf_counter()
        package = Path(__file__).parent
        sources = {name: sha256((package / name).read_bytes()).hexdigest() for name in
                   ('neural_contact.py', 'neural_arena.py', 'neural_ppo.py', 'bot_ai.py',
                    'bot_elo_matches.py', 'bot_match_strategy.py', 'bot_elo_supplies.py',
                    'bot_policy_evaluation.py', 'arena.py', 'bot_navigation.py')}
        protocol = dict(weights=sha256(raw).hexdigest(), map=MAP, seed=SEED, sample_seed=SAMPLE_SEED,
                        lineup=LINEUP, side=SIDE, decision_cadence=CADENCE,
                        intervention=(SEARCH_RULE if args.pre_contact else RULE).format(ordinal=args.decision_ordinal),
                        decision_ordinal=args.decision_ordinal, rival='stock',
                        combat_controller=args.combat_controller, physics='ordinary equipped mirrored Tier X seven-a-side native Encounter',
                        native_adapter=sources['neural_arena.py'], NN=sources['neural_ppo.py'])
        first = _arm(game, NeuralPolicy.from_bytes(raw), False, args.combat_controller, args.decision_ordinal, args.pre_contact)
        second = _arm(game, NeuralPolicy.from_bytes(raw), True, args.combat_controller, args.decision_ordinal, args.pre_contact)
        receipt = _compare(first, second, args.pre_contact)
        receipt.update(protocol=protocol, source_sha256=sources, wall_seconds=time.perf_counter()-start,
                       receipt_type='Paired inference diagnostic only; the forced action is not sampled from the model and is never used for training.')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(args.output, (json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f'{error}\n')
    differences = receipt['pre_contact_differing_inputs' if args.pre_contact else 'actual_visible_differing_inputs']
    print(f"Verified {differences} differing inputs during the selected phase and "
          f"{receipt['peak_separation_metres']:.3f} m peak separation. Receipt saved to {args.output}.")


if __name__ == '__main__':
    main()
