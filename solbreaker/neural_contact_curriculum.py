"""Training-only 7v7 starts with a seeded native opening and a simultaneous neural handoff."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .bot_elo_matches import run_game
from .neural_arena import COMBAT_CONTROLLERS, SCHEMA, TeamController, _participant


FORMAT = 'solbreaker-neural-contact-start-v1'
SCORES = ('shots', 'hits', 'damage', 'kills', 'distance')


def _scores(arena):
    return {str(team): {field: sum(getattr(tank, field) for tank in arena.vehicles.values() if tank.team == team)
                        for field in SCORES} for team in (1, 2)}


def _personal_sight(arena):
    evidence = []
    for entity, ai in arena.training_bots.items():
        tank = arena.vehicles[entity]
        if not tank.alive or entity in arena.disabled_training_bots:
            continue
        seen = sum(1 for rival in ai.visible if rival in arena.vehicles and
                   arena.vehicles[rival].team != tank.team and arena.vehicles[rival].alive)
        if seen:
            team, slot = arena.spawn_slots[entity]
            evidence.append(dict(team=team, slot=slot, visible_rivals=seen))
    return evidence


class _Opening:
    def __init__(self, arena, mode):
        self.arena = arena
        self.mode = mode
        self.checked_tick = None
        self.first_contact = None
        self.handoff = None

    def poll(self, now):
        arena = self.arena
        if self.first_contact is None and self.checked_tick != arena.step_count:
            self.checked_tick = arena.step_count
            contacts = _personal_sight(arena)
            if contacts:
                self.first_contact = dict(tick=arena.step_count, seconds=now-arena.started, observers=contacts)
        if self.handoff is None and (self.mode == 'cold' or self.first_contact is not None):
            self.handoff = dict(tick=arena.step_count, seconds=now-arena.started, scores=_scores(arena))
        return self.handoff is not None


class _TrainingTeam(TeamController):
    """Before handoff an empty order map leaves the seeded ordinary director in charge."""
    def __init__(self, opening, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.opening = opening
        self.first_actions = None

    def step(self, now):
        if self.first_actions is None:
            if not self.opening.poll(now):
                return
            # A policy that starts mid-game must not catch up missed spawn-time decisions.
            self.next_decision = now
            super().step(now)
            self.first_actions = [self.actions.get(entity) for entity in self.slots]
            return
        if self.opening.first_contact is None:
            self.opening.poll(now)
        super().step(now)


def collect_training_game(game, map_key, seed, lineup, learner_side, learner_policy, opponent_policy, *,
                          start='contact', sample_seed=0, deterministic=False, decision_seconds=4.,
                          combat_controller='supplies'):
    """Return an ordinary native receipt and only the learner's on-policy portion of the room.

    Both sides use the same stock-rule opening and the specified combat controls. In contact mode,
    the first personal sighting by either living team starts both recurrent policies with zero
    memory at the same simulation instant. A room ending without handoff has an empty trajectory.
    The battle clock, vehicles, health, score and all world state carry through the handoff.
    """
    if start not in ('cold', 'contact') or combat_controller not in COMBAT_CONTROLLERS:
        raise ValueError('Choose a cold or contact training start and a supported combat controller')
    if (isinstance(decision_seconds, bool) or not math.isfinite(decision_seconds)
            or not 1 <= decision_seconds <= 60):
        raise ValueError('Choose a decision cadence between one and sixty seconds')
    if not all(callable(getattr(policy, 'act', None)) for policy in (learner_policy, opponent_policy)):
        raise ValueError('Supply a movement policy object for each side')
    first, _ = _participant(learner_policy, None, 'neural', combat_controller)
    second, _ = _participant(opponent_policy, None, 'neural-opponent', combat_controller)
    controllers = {}

    def begin(director, entries):
        del entries
        opening = _Opening(director.arena, start)
        for team, policy in ((learner_side, learner_policy), (3 - learner_side, opponent_policy)):
            rng = np.random.default_rng(np.random.SeedSequence([sample_seed, team]))
            ctrl = _TrainingTeam(opening, director, team, policy, rng, deterministic,
                                 decision_seconds, record=team == learner_side)
            director.neural_teams[team] = controllers[team] = ctrl
        for ctrl in controllers.values():
            ctrl.step(director.arena.started)

    receipt = run_game(Path(game), map_key, seed, lineup, learner_side, first, second, on_start=begin)
    learner = controllers[learner_side]
    opening = learner.opening
    final = _scores(opening.arena)
    before = opening.handoff['scores'] if opening.handoff is not None else final
    after = {team: {k: final[team][k] - value for k, value in scores.items()} for team, scores in before.items()}
    for team, earned in final.items():
        if any(receipt['teams'][team][k] != earned[k] for k in ('shots', 'hits', 'damage', 'kills')):
            raise RuntimeError('Curriculum phase scores do not match the final native scorecard')
    activity = receipt['activity']
    receipt.update(neural_schema=SCHEMA, combat_controller=combat_controller,
                   neural={str(team): ctrl.activity() for team, ctrl in controllers.items()})
    receipt['combat_supplies'] = {
        str(team): dict(tactical=spec.tactical, consumable_uses=dict(activity['consumable_uses'][team]),
                        shell_switches=activity['tactical'].get(team, {}).get('shell_switches', 0))
        for team, spec in ((learner_side, first), (3 - learner_side, second))}
    receipt['curriculum'] = dict(format=FORMAT, training_only=True, start=start, opening='seeded-native-stock-orders',
                                 first_personal_contact=opening.first_contact, handoff=opening.handoff,
                                 eligible=opening.handoff is not None, warmup_scores=before, post_handoff_scores=after,
                                 first_policy_actions={str(team): ctrl.first_actions for team, ctrl in controllers.items()})
    trajectory = learner.trajectory(receipt['winner']) if learner.frames else {}
    return receipt, trajectory


def main(argv=None):
    from .connection import atomic_write
    from .neural_ppo import NeuralPolicy
    from .resource_source import resolve_resource_root
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('game', 'learner', 'opponent', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--map', default='fort', dest='map_key')
    parser.add_argument('--seed', type=int, default=34764260)
    parser.add_argument('--lineup', type=int, choices=(0, 1), default=0)
    parser.add_argument('--side', type=int, choices=(1, 2), default=1)
    parser.add_argument('--sample-seed', type=int, default=56113)
    parser.add_argument('--greedy', action='store_true', help='choose the highest-probability legal movement on each side')
    args = parser.parse_args(argv)
    try:
        game = resolve_resource_root(args.game)
        if args.output.exists() or args.output.resolve().is_relative_to(game.resolve()):
            raise ValueError('Choose a new JSON receipt outside the installed resources')
        torch.set_num_threads(1)
        raw = []
        for path in (args.learner, args.opponent):
            with path.open('rb') as stream:
                payload = stream.read((8 << 20) + 1)
            if len(payload) > 8 << 20:
                raise ValueError('Neural checkpoint exceeds the supported size')
            raw.append(payload)
        models = [NeuralPolicy.from_bytes(blob, device='cpu') for blob in raw]
        rows = {}
        for start in ('cold', 'contact'):
            room, trajectory = collect_training_game(game, args.map_key, args.seed, args.lineup, args.side, *models,
                                                    start=start, sample_seed=args.sample_seed, deterministic=args.greedy)
            rows[start] = dict(receipt=room, learner_frames=len(trajectory.get('rewards', ())),
                               terminal_reward=float(trajectory['rewards'][-1]) if trajectory else None)
        if rows['cold']['receipt']['entry'] != rows['contact']['receipt']['entry']:
            raise RuntimeError('Matched training starts have different native entries')
        report = dict(format=FORMAT, training_only=True, map=args.map_key, seed=args.seed, lineup=args.lineup,
                      learner_side=args.side, sample_seed=args.sample_seed, deterministic=args.greedy,
                      learner_sha256=sha256(raw[0]).hexdigest(), opponent_sha256=sha256(raw[1]).hexdigest(),
                      adapter_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), arms=rows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(args.output, (json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+'\n').encode())
        print(f"Saved matched native training starts to {args.output}.")
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
