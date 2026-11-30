"""Collect native scripted movement decisions and warm-start the recurrent actor by imitation."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .bot_elo_series import ENGINE_SOURCES, _run_lock, _save, _source
from .connection import atomic_write


FORMAT = 'solbreaker-scripted-actor-demonstrations-v1'
PROJECTED = 'solbreaker-incumbent-motion-v1'
FIELDS = ('obs', 'mask', 'actions', 'alive')
CADENCE = 4.
MAX_BYTES = 2 << 20


def _read(path):
    return json.loads(path.read_bytes())


def _hash(data):
    return sha256(data).hexdigest()


def _schedule(training, validation, games_per_map, seed):
    maps = (*training, *validation)
    if not training or not validation or len(set(maps)) != len(maps):
        raise ValueError('Supply disjoint, unique training and validation maps')
    if not 1 <= games_per_map <= 1024 or seed < 0:
        raise ValueError('Choose a nonnegative seed and between 1 and 1024 games per map')
    cases = []
    for repeat in range(games_per_map):
        for index, key in enumerate(maps):
            native_seed = int.from_bytes(sha256(f'{FORMAT}/{seed}/{key}/{repeat}'.encode()).digest()[:4], 'big')
            cases.append(dict(map=key, seed=native_seed, lineup=(repeat + index // 2) % 2,
                              side=1 + (repeat + index) % 2, split='train' if key in training else 'validation'))
    return cases


def _check_rows(rows, *, projected=False):
    from .neural_arena import ACTION_DIM, OBS_DIM, ScriptedPolicy

    obs, mask, labels, alive = (rows[k] for k in FIELDS)
    if (obs.ndim != 3 or obs.shape[1:] != (7, OBS_DIM) or not 0 < len(obs) <= 107
            or obs.dtype != np.float32 or not np.isfinite(obs).all()
            or mask.shape != (*obs.shape[:2], ACTION_DIM) or mask.dtype != np.bool_
            or alive.shape != obs.shape[:2] or alive.dtype != np.bool_
            or labels.shape != obs.shape[:2] or labels.dtype != np.int64
            or not mask[:, :, 0].all() or not np.array_equal(alive, obs[:, :, 0] > .5)):
        raise ValueError('Malformed native scripted observations, masks or actions')
    if projected:
        trusted = rows['label_mask']
        if (trusted.dtype != np.bool_ or trusted.shape != alive.shape or (trusted & ~alive).any()
                or (labels[~trusted] != 0).any() or (labels < 0).any() or (labels >= ACTION_DIM).any()
                or not np.take_along_axis(mask, labels[..., None], axis=-1)[..., 0][trusted].all()):
            raise ValueError('Projected motion labels must identify legal actions of living seats')
        return

    teacher = ScriptedPolicy()
    for i in range(len(obs)):
        expected = teacher.act(obs[i], mask[i], None, None, deterministic=True, alive=alive[i])[0]
        if not np.array_equal(expected, labels[i]):
            raise ValueError('Recorded action does not match the frozen scripted comparator')
    if not (alive & (mask.sum(-1) > 1)).any():
        raise ValueError('This demonstration contains no living seat with a legal choice')


def _example(root, index, case, *, projected=False, plan_pin=None):
    receipt = _read(root / f'room-{index:05}.json')
    if projected:
        if plan_pin is None:
            from .neural_evaluation import _digest
            plan_pin = _digest(_read(root / 'plan.json'))
        if receipt.get('plan_sha256') != plan_pin:
            raise ValueError('Projected room receipt belongs to a different collection plan')
    datafile = root / f'room-{index:05}.npz'
    with datafile.open('rb') as stream:
        raw = stream.read(MAX_BYTES + 1)
    if (receipt['case'] != case or len(raw) > MAX_BYTES or _hash(raw) != receipt['trajectory_sha256']):
        raise ValueError('A native scripted demonstration changed or belongs to a different game')
    from .neural_arena import OBS_DIM, ACTION_DIM
    from .neural_ppo import _unpack
    frames = receipt['frames']
    if type(frames) is not int or not 1 <= frames <= 107 or min(receipt['ticks'], receipt['native_steps']) <= 0:
        raise ValueError('Invalid native trajectory length or physics receipt')
    specs = {
        'obs': ((frames, 7, OBS_DIM), np.dtype('float32')),
        'mask': ((frames, 7, ACTION_DIM), np.dtype('bool')),
        'actions': ((frames, 7), np.dtype('int64')),
        'alive': ((frames, 7), np.dtype('bool')),
    }
    if projected:
        specs['label_mask'] = specs['alive']
    rows = _unpack(raw, specs)
    _check_rows(rows, projected=projected)
    return rows, receipt


def collect(game, output, training, validation, *, games_per_map=1, seed=387018):
    from .map_catalog import load_map_spec
    from .neural_arena import SCHEMA, collect_game
    from .resource_source import resolve_resource_root

    game = resolve_resource_root(game)
    cases = _schedule(training, validation, games_per_map, seed)
    geometry = {key: _hash(load_map_spec(game, key).geometry_path.read_bytes()) for key in (*training, *validation)}
    if {geometry[k] for k in training} & {geometry[k] for k in validation}:
        raise ValueError('Training and validation include the same physical map geometry')
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    plan = dict(format=FORMAT, schema=SCHEMA, cases=cases, geometry=geometry, seed=seed, cadence=CADENCE,
                teacher='scripted', opponent='stock', sources=_source((*ENGINE_SOURCES, 'neural_arena.py')))
    with _run_lock(root):
        plan_file = root / 'plan.json'
        if plan_file.exists() and _read(plan_file) != plan:
            raise ValueError('Existing examples belong to a different game plan or native implementation')
        if not plan_file.exists():
            _save(plan_file, plan)
        for index, case in enumerate(cases):
            path = root / f'room-{index:05}.json'
            if path.exists():
                _example(root, index, case)
                continue
            game_receipt, trajectory = collect_game(game, case['map'], case['seed'], case['lineup'],
                                                    case['side'], 'scripted', 'stock', deterministic=True,
                                                    decision_seconds=CADENCE)
            rows = {k: trajectory[k] for k in FIELDS}
            _check_rows(rows)
            buffer = BytesIO()
            np.savez(buffer, **rows)
            data = buffer.getvalue()
            atomic_write(root / f'room-{index:05}.npz', data)
            _save(path, dict(case=case, trajectory_sha256=_hash(data), entry_sha256=game_receipt['entry_sha256'],
                             winner=game_receipt['winner'], ticks=game_receipt['native']['ticks'],
                             native_steps=game_receipt['native']['native_ground_steps'], frames=len(rows['obs'])))
            print(f"Collected {index + 1}/{len(cases)} games ({case['map']}, {case['split']}).", flush=True)
    return plan


# World-space (east, north) heading of each action index, starting with hold.
_COMPASS = ((0, 0), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
_QUARTER_TURN = np.array(((0, 1), (-1, 0)), np.int8)
_MIRROR = np.diag(np.array((-1, 1), np.int8))
D4 = tuple(np.linalg.matrix_power(_QUARTER_TURN, turn) @ reflection
           for reflection in (np.eye(2, dtype=np.int8), _MIRROR) for turn in range(4))


def transform_room(rows, matrix):
    """Transform all horizontal vectors and compass labels of a complete recurrent episode."""
    from .neural_arena import MENU_OFFSET

    source = rows['obs']
    obs = source.copy()
    # Ego yaw, flag offset and normalized location, then friendly offsets/headings and visible rival offsets.
    horizontal = [3, 6, 12]
    for slot in range(6):
        horizontal.extend((17 + 6 * slot, 20 + 6 * slot))
    horizontal.extend(53 + 6 * slot for slot in range(7))
    for first in horizontal:
        obs[..., first:first + 2] = source[..., first:first + 2] @ matrix.T

    permutation = np.array([_COMPASS.index(tuple(vector)) for vector in np.asarray(_COMPASS) @ matrix.T])
    old_indices = np.argsort(permutation)
    menu = source[..., MENU_OFFSET:].reshape(*source.shape[:2], 9, 4)[..., old_indices, :].copy()
    menu[..., 1:3] = menu[..., 1:3] @ matrix.T
    obs[..., MENU_OFFSET:] = menu.reshape(*source.shape[:2], -1)
    return dict(rows, obs=obs, mask=rows['mask'][..., old_indices], actions=permutation[rows['actions']])


def _resolve_scripted_ties(rows):
    """The exact scripted argmin picks the lowest index when two offered distances tie."""
    from .neural_arena import MENU_OFFSET, ScriptedPolicy
    teacher = ScriptedPolicy()
    corrected = 0
    for t, (obs, mask) in enumerate(zip(rows['obs'], rows['mask'])):
        expected = teacher.act(obs, mask, None, None)[0]
        changed = np.flatnonzero(rows['actions'][t] != expected)
        if len(changed):
            offered = obs[changed, MENU_OFFSET:].reshape(-1, 9, 4)
            delta = obs[changed, None, 6:8] * 4. - offered[..., 1:3]
            distances = (delta * delta).sum(axis=-1)
            at = np.arange(len(changed))
            if not np.array_equal(distances[at, expected[changed]], distances[at, rows['actions'][t, changed]]):
                raise ValueError('A transformed scripted label disagrees with a strictly closer available option')
            rows['actions'][t, changed] = expected[changed]
            corrected += len(changed)
    return corrected


def _bouts(rows):
    """Return inverse length and first frame of each trusted per-seat hold or move run."""
    eligible = rows['alive'] & rows['label_mask'] & (rows['mask'].sum(-1) > 1)
    weights = np.zeros(eligible.shape, dtype=np.float32)
    onsets = np.zeros(eligible.shape, dtype=bool)
    moving = rows['actions'] != 0
    for seat in range(eligible.shape[1]):
        for is_move in (False, True):
            selected = eligible[:, seat] & (moving[:, seat] == is_move)
            edges = np.flatnonzero(np.diff(np.pad(selected, (1, 1))))
            for start, stop in edges.reshape(-1, 2):
                weights[start:stop, seat] = 1.0 / (stop - start)
                onsets[start, seat] = True
    return weights, onsets


def _sequence(model, rows, *, tally=None, weights=None, bout_diagnostics=None):
    import torch
    from torch.nn import functional as F

    obs, mask, labels, alive = (torch.from_numpy(rows[k]) for k in FIELDS)
    logits, _ = model.actor.sequence(obs, mask, alive=alive)
    eligible = alive & (mask.sum(-1) > 1)
    if 'label_mask' in rows:
        eligible &= torch.from_numpy(rows['label_mask'])
    scores, actions = logits[eligible], labels[eligible]
    if not len(actions):
        return None, 0, 0
    if weights is None:
        loss = F.cross_entropy(scores, actions)
    else:
        selected = torch.from_numpy(weights)[eligible]
        loss = (F.cross_entropy(scores, actions, reduction='none') * selected).sum() / selected.sum()
    predictions = scores.argmax(-1)
    if tally is not None:
        observed = obs[..., 15][eligible] > 0
        pair = actions * 9 + predictions
        for matrix, pairs in zip(tally, (pair, pair[observed])):
            matrix += np.bincount(pairs.numpy(), minlength=81).reshape(9, 9)
    if bout_diagnostics is not None:
        weights, onsets = _bouts(rows)
        selected = torch.from_numpy(weights)[eligible]
        at_onset = torch.from_numpy(onsets)[eligible]
        observed = obs[..., 15][eligible] > 0
        pair = actions * 9 + predictions
        error = F.cross_entropy(scores, actions, reduction='none')
        bout_diagnostics['cross_entropy'] = float((error * selected).sum() / selected.sum())
        for key, mask in (('all', at_onset), ('personally_visible', at_onset & observed)):
            bout_diagnostics[key] = np.bincount(pair[mask].numpy(), minlength=81).reshape(9, 9)
    return loss, int((predictions == actions).sum().detach()), len(actions)


def _counts(matrix):
    total = int(matrix.sum())
    correct = int(matrix.trace())
    return dict(decisions=total, exact_correct=correct, exact_accuracy=correct / total if total else None,
                actual_by_action=matrix.sum(1).tolist(), predicted_by_action=matrix.sum(0).tolist(),
                correct_by_action=matrix.diagonal().tolist(),
                hold_move_confusion=[[int(matrix[0, 0]), int(matrix[0, 1:].sum())],
                                     [int(matrix[1:, 0].sum()), int(matrix[1:, 1:].sum())]])


def _evaluate(model, root, cases, *, projected, plan_pin):
    import torch

    result = []
    tally = np.zeros((2, 9, 9), np.int64)
    onset_totals = dict(all=np.zeros((9, 9), np.int64), personally_visible=np.zeros((9, 9), np.int64))
    with torch.no_grad():
        for index, case in cases:
            rows, receipt = _example(root, index, case, projected=projected, plan_pin=plan_pin)
            diagnostics = {} if projected else None
            loss, correct, count = _sequence(model, rows, tally=tally, bout_diagnostics=diagnostics)
            game = dict(map=case['map'], seed=case['seed'], source_sha256=receipt['trajectory_sha256'],
                        cross_entropy=float(loss) if count else None, correct=correct, decisions=count,
                        living_choices=int((rows['alive'] & (rows['mask'].sum(-1) > 1)).sum()))
            if diagnostics:
                game['bout_cross_entropy'] = diagnostics['cross_entropy']
                game['bout_onsets'] = {key: _counts(diagnostics[key]) for key in onset_totals}
                for key, total in onset_totals.items():
                    total += diagnostics[key]
            result.append(game)
    usable = [row for row in result if row['decisions']]
    if not usable:
        raise ValueError('No trusted movement labels with at least two choices in this map split')
    metrics = dict(rooms=len(result), contributing_rooms=len(usable), decisions=sum(row['decisions'] for row in usable),
                living_choices=sum(row['living_choices'] for row in result),
                mean_room_cross_entropy=sum(row['cross_entropy'] for row in usable) / len(usable),
                mean_room_accuracy=sum(row['correct'] / row['decisions'] for row in usable) / len(usable),
                counts=dict(all=_counts(tally[0]), personally_visible=_counts(tally[1])),
                games=result)
    if projected:
        metrics['mean_room_bout_cross_entropy'] = sum(row['bout_cross_entropy'] for row in usable) / len(usable)
        metrics['bout_onsets'] = {key: _counts(matrix) for key, matrix in onset_totals.items()}
    return metrics


def fit(demos, output, *, seed=387018, epochs=12, initial=None, augmentation='none', loss_weighting='frame'):
    import tempfile
    import torch
    from .neural_arena import SCHEMA
    from .neural_ppo import NeuralPolicy

    root, output = Path(demos), Path(output)
    if output.exists():
        raise ValueError('Choose a new output directory to preserve existing checkpoints')
    if not 1 <= epochs <= 1000 or seed < 0:
        raise ValueError('Choose a nonnegative seed and between 1 and 1000 supervised epochs')
    if augmentation not in ('none', 'd4'):
        raise ValueError('Choose none or d4 training augmentation')
    raw_plan = (root / 'plan.json').read_bytes()
    plan = json.loads(raw_plan)
    projected = plan.get('format') == PROJECTED
    if loss_weighting not in ('frame', 'bout') or (loss_weighting == 'bout' and not projected):
        raise ValueError('Choose frame weighting or use bout weighting on projected incumbent demonstrations')
    from .neural_evaluation import _digest
    plan_pin = _digest(plan) if projected else None
    teacher = 'win-seeking-observed-movement' if projected else 'scripted'
    if (plan.get('format') not in (FORMAT, PROJECTED)
            or (plan.get('schema'), plan.get('teacher'), plan.get('opponent'), plan.get('cadence'))
            != (SCHEMA, teacher, 'stock', CADENCE)):
        raise ValueError('Expected native scripted or projected incumbent demonstrations')
    if projected:
        import re
        if (plan.get('projection') != 'continuous-four-second-motion-v1' or
                not all(re.fullmatch(r'[a-f0-9]{64}', str(plan.get(k))) for k in ('position_sha256', 'capture_routes_sha256'))):
            raise ValueError('Projected demonstrations need a recorded projection protocol and frozen teacher fingerprints')
    cases = plan['cases']
    training = [(i, c) for i, c in enumerate(cases) if c['split'] == 'train']
    validation = [(i, c) for i, c in enumerate(cases) if c['split'] == 'validation']
    maps = plan['geometry']
    if (not training or not validation or len(training) + len(validation) != len(cases)
            or {maps[c['map']] for _, c in training} & {maps[c['map']] for _, c in validation}
            or len({(c['map'], c['seed'], c['side'], c['lineup']) for c in cases}) != len(cases)):
        raise ValueError('Require separate native rooms and physical maps for training and validation')

    torch.set_num_threads(1)
    if initial is None:
        model = NeuralPolicy(seed=seed)
    else:
        model = NeuralPolicy.load(initial, device='cpu')
    initial_sha = _hash(model.to_bytes())
    def critic_sha():
        digest = sha256()
        for param in model.critic.parameters():
            digest.update(param.detach().cpu().numpy().tobytes())
        return digest.hexdigest()
    original_critic = critic_sha()
    splits = (('training', training), ('validation', validation))
    before = {name: _evaluate(model, root, group, projected=projected, plan_pin=plan_pin) for name, group in splits}
    updates = 0
    ties = 0
    views = D4 if augmentation == 'd4' else (None,)
    optimizer = torch.optim.Adam(model.actor.parameters(), lr=.0003)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for chosen in rng.permutation(len(training)):
            index, case = training[chosen]
            rows, _ = _example(root, index, case, projected=projected, plan_pin=plan_pin)
            weights = _bouts(rows)[0] if loss_weighting == 'bout' else None
            optimizer.zero_grad(set_to_none=True)
            for matrix in views:
                view = rows if matrix is None else transform_room(rows, matrix)
                if matrix is not None and not projected:
                    ties += _resolve_scripted_ties(view)
                loss, _, count = _sequence(model, view, weights=weights)
                if not count:
                    break
                (loss / len(views)).backward()
            if not count:
                continue
            torch.nn.utils.clip_grad_norm_(model.actor.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
    if original_critic != critic_sha():
        raise RuntimeError('Supervised initialization changed the centralized critic')
    after = {name: _evaluate(model, root, group, projected=projected, plan_pin=plan_pin) for name, group in splits}
    raw = model.to_bytes()
    report = dict(format=plan['format'], teacher=teacher, plan_sha256=_hash(raw_plan), seed=seed, epochs=epochs, actor_updates=updates,
                  learning_rate=.0003, grad_norm_limit=.5, parameters=model.parameter_counts(),
                  augmentation=augmentation, training_views_per_room=len(views), scripted_tie_corrections=ties,
                  counts_order='Rows are teacher labels, columns are predictions. Action codes are hold, N, NE, E, SE, S, SW, W, NW.',
                  initial_sha256=initial_sha, critic_sha256=original_critic, model_sha256=_hash(raw),
                  loss_weighting=loss_weighting,
                  weighting=('One update per full room per epoch, averaging trusted living seat decisions with at least two actions.'
                             if loss_weighting == 'frame' else
                             'One update per full room per epoch. Each uninterrupted trusted hold or move bout per seat has equal weight.'),
                  scope=('Agreement with trusted projections of observed incumbent movement.' if projected else
                         'Agreement with the scripted reachable-flag comparator on its own trajectories.'),
                  before=before, after=after, sources=_source(('neural_teacher.py', 'neural_ppo.py', 'neural_arena.py')))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'complete'
        stage.mkdir()
        atomic_write(stage / 'model.npz', raw)
        _save(stage / 'report.json', report)
        stage.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    record = sub.add_parser('collect', help='record or resume ordinary scripted-versus-stock 7v7 games, one at a time')
    record.add_argument('--game', type=Path, required=True, help='supported game .app or Steam depot')
    record.add_argument('--output', type=Path, required=True, help='demonstration directory')
    record.add_argument('--training-maps', nargs='+', required=True, metavar='KEY')
    record.add_argument('--validation-maps', nargs='+', required=True, metavar='KEY')
    record.add_argument('--games-per-map', type=int, default=1)
    record.add_argument('--seed', type=int, default=387018)
    train = sub.add_parser('fit', help='train the actor on saved demonstrations and score separate map rooms')
    train.add_argument('--demos', type=Path, required=True)
    train.add_argument('--output', type=Path, required=True, help='new directory for model.npz and report.json')
    train.add_argument('--initial', type=Path, help='optional existing neural checkpoint to initialize')
    train.add_argument('--augmentation', choices=('none', 'd4'), default='none',
                       help='average each training update over eight square rotations/reflections')
    train.add_argument('--epochs', type=int, default=12)
    train.add_argument('--loss-weighting', choices=('frame', 'bout'), default='frame',
                       help='weight each trusted frame equally, or each continuous trusted hold/move bout in projected demonstrations')
    train.add_argument('--seed', type=int, default=387018)
    args = parser.parse_args(argv)
    try:
        if args.command == 'collect':
            collect(args.game, args.output, args.training_maps, args.validation_maps,
                    games_per_map=args.games_per_map, seed=args.seed)
        else:
            report = fit(args.demos, args.output, initial=args.initial, epochs=args.epochs,
                         seed=args.seed, augmentation=args.augmentation, loss_weighting=args.loss_weighting)
            print(f"Saved {args.output / 'model.npz'}; validation teacher agreement "
                  f"{report['after']['validation']['mean_room_accuracy']:.1%}.")
    except (OSError, ValueError, ImportError, KeyError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
