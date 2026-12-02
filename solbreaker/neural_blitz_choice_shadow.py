"""Collect the stock director's roster choices while a frozen policy plays an offline game."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from .bot_elo_matches import PolicySpec, run_game
from .bot_elo_series import _save
from .connection import atomic_write
from .neural_blitz_combat_eval import check_entry
from .neural_blitz_combat_ppo import CombatPolicy
from .neural_blitz_combat_room import Team, collect_game
from .neural_evaluation import _asset_paths, _assets_digest
from .neural_training import _worker_environment
from .resource_source import resolve_resource_root


def collect_shadow(game, case, model):
    """Record the first ordinary nomination per seat/interval before the policy override."""
    side = case['side']
    evidence = []
    lag_ticks = []
    counts = Counter()

    def start(director, entries):
        arena = director.arena
        if arena.players or arena.step_count or len(entries) != 14:
            raise ValueError('A fresh all-bot native room is required')
        team = Team(director, side, model, np.random.default_rng(0), True)
        interval = round(1 / arena.STEP)
        last = round(arena.battle_seconds / arena.STEP)
        perceive = director._perceive
        nominate = director._finisher_target
        submit = arena._fire_vehicle
        seen = set()

        def sample(tick):
            team.sample(tick * arena.STEP)
            frame = team.frames[-1]
            evidence.append(dict(obs=frame['obs'], mask=frame['mask'], alive=frame['alive'],
                                 teacher_actions=np.full(7, -1, np.int8)))
            seen.clear()

        def update(due, now):
            perceive(due, now)
            tick = arena.step_count
            if 0 < tick < last and tick % interval == 0:
                sample(tick)

        def choose(bot, ai, candidates, chosen, now):
            stock = nominate(bot, ai, candidates, chosen, now)
            if bot.team != side:
                return stock
            i = team.slots[bot.entity_id]
            if i not in seen:
                seen.add(i)
                frame = evidence[-1]
                code = team.codes.get(stock)
                if code and frame['mask'][i, 1:].sum() >= 2 and frame['mask'][i, code]:
                    counts['proposed_legal_at_observation'] += 1
                    # Other seats may already have changed the slate since the
                    # policy observation. Require the same legal slots and HP.
                    current, mask, _ = team.observe(now - arena.started)
                    def slate(obs):
                        return obs[i, 5:].reshape(7, 3)[:, :2]
                    if (np.array_equal(mask[i], frame['mask'][i]) and
                            np.array_equal(current[i, [0, 1, 2, 4]], frame['obs'][i, [0, 1, 2, 4]]) and
                            np.array_equal(slate(current), slate(frame['obs']))):
                        frame['teacher_actions'][i] = code
                        lag_ticks.append(arena.step_count - round(team.frames[-1]['timestamps'] / arena.STEP))
            return team.nominate(bot, ai, stock)

        def authorize(bot, now):
            return team.submission(bot, now, submit) if bot.team == side else submit(bot, now)

        sample(0)
        director._perceive = update
        director._finisher_target = choose
        arena._fire_vehicle = authorize

    row = run_game(game, case['map'], case['seed'], case['lineup'], side,
                   PolicySpec('roster-choice'), PolicySpec('stock'), on_start=start)
    check_entry(row['entry'], row['entry_sha256'])
    data = {k: np.stack([frame[k] for frame in evidence]) for k in evidence[0]}
    known = data['teacher_actions'] > 0
    previous = data['obs'][..., 7::3] > .5
    counts.update(multi_option_nominations=int(known.sum()), with_previous=int((known & previous.any(-1)).sum()))
    return row, data, dict(counts, max_label_lag_ticks=max(lag_ticks, default=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--map', default='canyon')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--lineup', type=int, choices=(0, 1), default=0)
    parser.add_argument('--side', type=int, choices=(1, 2), default=1)
    parser.add_argument('--verify-parity', action='store_true')
    args = parser.parse_args()
    # Reserve fresh seeds outside all the regular PPO, teacher and evaluation schedules.
    if not 205_000_000 <= args.seed < 210_000_000:
        parser.error('Choose a shadow training seed in [205000000, 210000000)')
    torch.set_num_threads(1)
    game = resolve_resource_root(args.game)
    blob = args.weights.read_bytes()
    model = CombatPolicy.from_bytes(blob)
    case = dict(map=args.map, seed=args.seed, lineup=args.lineup, side=args.side)
    if args.output.exists():
        parser.error('Choose a fresh output directory for this game')
    with _worker_environment():
        row, data, counts = collect_shadow(game, case, model)
        if args.verify_parity:
            reference, _ = collect_game(game, args.map, args.seed, args.lineup, args.side, model, deterministic=True)
            for field in ('entry_sha256', 'winner', 'teams'):
                if reference[field] != row[field]:
                    raise RuntimeError(f'Shadow collection changed the room {field}')
            for key, value in reference['native'].items():
                if key not in ('step_wall_seconds', 'setup_wall_seconds', 'simulation_speed') and row['native'][key] != value:
                    raise RuntimeError(f'Shadow collection changed native {key}')
    stream = BytesIO()
    np.savez_compressed(stream, **data)
    batch = stream.getvalue()
    asset_paths = _asset_paths(game, [case])
    assets = [path.relative_to(game).as_posix() for path in asset_paths]
    source_names = ('neural_blitz_choice_shadow', 'neural_blitz_combat_room', 'neural_blitz_combat_ppo',
                    'arena', 'bot_ai', 'bot_elo_matches', 'bot_policy_evaluation')
    sources = {name: sha256(Path(__file__).with_name(name + '.py').read_bytes()).hexdigest()
               for name in source_names}
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_write(args.output / 'choices.npz', batch)
    result = dict(format='solbreaker-native-shadow-choices-v1', case=case, counts=counts,
                  sources=sources, game_build_sha256=sha256((game / 'Data/version.txt.dvpl').read_bytes()).hexdigest(),
                  game_assets_sha256=_assets_digest(game, assets),
                  weight_sha256=sha256(blob).hexdigest(), choices_sha256=sha256(batch).hexdigest(),
                  reference_verified=args.verify_parity, entry_sha256=row['entry_sha256'], winner=row['winner'])
    _save(args.output / 'room.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
