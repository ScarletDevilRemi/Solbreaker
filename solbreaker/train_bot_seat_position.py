"""Learn recorder-seat minimap preferences in loadout- and spawn-matched local Encounter rooms."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

import numpy as np

from .bot_policy_evaluation import run_match
from .bot_position_policy import ACTIONS, GEOMETRY, PERIOD, STATE, WIDTH, PositionPolicy
from .bot_replay_evaluation import _prepare, matched_resources
from .bot_training_output import stable_training_sources
from .connection import atomic_write
from .replay_inspector import DATA_MEMBER, DEFAULT_MAX_BYTES, _member
from .resource_source import resolve_resource_root


FIT_SEEDS = ((81101, 81102), (81103, 81104))
TUNE_SEEDS = (81211,)
CONFIRM_SEEDS = (81301, 81302)
TRANSFER_MAPS = ('holland', 'rock', 'mountain')
TRANSFER_SEEDS = (81401, 81402)
FAMILIES = (('stock',), ('circle',), ('ally', 'group'), ('course',), ('lane_left', 'lane_right'))
FAMILY_STATE = (None, 'late', 'ally_distance')
OUTCOMES = ('damage_per_hp', 'damage', 'damage_share', 'damage_rank', 'result', 'survived', 'shots', 'hits')


def representation():
    """Pool related action choices and share spatial coefficients on both sides of any map."""
    stride = 1 + len(STATE)
    columns = []
    for family in FAMILIES:
        for condition in FAMILY_STATE:
            col = np.zeros(WIDTH)
            offset = 0 if condition is None else 1 + STATE.index(condition)
            for action in family:
                col[ACTIONS.index(action)*stride + offset] = 1.
            columns.append(col)
    for name in ('travel', 'flag_gain', 'nearest_gain', 'group_gain', 'course_alignment',
                 'map_advance', 'absolute_grade', 'local_relief'):
        col = np.zeros(WIDTH)
        col[WIDTH - len(GEOMETRY) + GEOMETRY.index(name)] = 1.
        columns.append(col)
    return np.stack(columns, axis=1)


BASIS = representation()


def symmetric_prior(policy):
    w = policy.weights.copy()
    blocks = w[:len(ACTIONS)*(1+len(STATE))].reshape(len(ACTIONS), -1)
    left, right = ACTIONS.index('lane_left'), ACTIONS.index('lane_right')
    blocks[left] = blocks[right] = .5*(blocks[left] + blocks[right])
    w[WIDTH-len(GEOMETRY)+GEOMETRY.index('lane_change')] = 0.
    return PositionPolicy(w)


def read_training_cases(paths, split):
    """Only open a scorecard or reconstruct a room after matching its training-stream fingerprint."""
    groups = [group for part in ('train', 'tune', 'test') for group in split[part]]
    if (not split['train'] or len(groups) != len(set(groups)) or
            any(not isinstance(g, str) or len(g) != 64 for g in groups)):
        raise ValueError('Expected nonempty, disjoint training groups')
    allowed = set(split['train'])
    selected = []
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            if archive.namelist().count(DATA_MEMBER) != 1:
                raise ValueError('Expected one replay stream')
            with archive.open(_member(archive, DATA_MEMBER, DEFAULT_MAX_BYTES)) as stream:
                digest = sha256()
                for block in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(block)
        if digest.hexdigest() in allowed:
            selected.append(path)
    matches = _prepare(selected, dict(train=sorted(allowed), tune=[], test=[]), 'recorded', 'recorded')
    return [(group, {k: ref[k] for k in ('map', 'teams', 'owner_slot', 'equipment', 'countdown')})
            for group, _, ref in matches]


def score(row, team, slot):
    roster = row['slots'][str(team)]
    tank = roster[slot]
    pool = sum(v['damage'] for v in roster)
    return dict(damage=tank['damage'], damage_per_hp=tank['damage']/tank['max_health'],
                damage_share=tank['damage']/pool if pool else 0.,
                damage_rank=1+sum(v['damage'] > tank['damage'] for v in roster),
                result=.5 if row['winner'] == 0 else float(row['winner'] == team),
                survived=int(tank['survived']), shots=tank['shots'], hits=tank['direct_hits'],
                decisions=row['position_policy'].get('decisions', 0),
                native_steps=row['native_ground_steps'], seconds=row['seconds'], speed=row['simulation_speed'])


class SeatReturns:
    """Centered action features and discounted scoreboard changes for a single game seat."""
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.transitions = []
        self.bot = None

    @staticmethod
    def potential(bot):
        return (bot.damage + .15*bot.assisted_damage + .22*bot.health)/bot.max_health

    def choose(self, arena, bot, now, features, scores):
        if self.bot is not None and self.bot is not bot:
            raise ValueError('Recorder-seat exploration reached a second actor')
        self.bot = bot
        mass = np.exp(np.clip((scores-scores.max())/.20, -32., 0.))
        prob = .45*mass/mass.sum() + .55/len(scores)
        selected = int(self.rng.choice(len(scores), p=prob))
        self.transitions.append((now-arena.started, (features[selected]-prob@features)@BASIS,
                                 self.potential(bot)))
        return selected

    def training_values(self, row, baseline):
        if self.bot is None:
            return np.empty((0, BASIS.shape[1])), np.empty(0)
        # Stock damage and survival form an action-independent baseline for this case and seed.
        # Apply it once, discounted from the end, so distant unrelated events receive less weight.
        next_time = row['seconds']
        next_score = self.potential(self.bot)
        terminal = (.35*(row['result']-baseline['result'])
                    - baseline['damage_per_hp'] - .22*baseline['survived'])
        value = terminal
        x, y = [], []
        for time, centered, before in reversed(self.transitions):
            value = next_score-before + .90**(max(0., next_time-time)/PERIOD)*value
            x.append(centered)
            y.append(np.clip(value, -4., 4.))
            next_time, next_score = time, before
        return np.asarray(x), np.asarray(y)


def fit(prior, previous, observations):
    """Equal room weights prevent long or high-contact maps from dominating a small replay collection."""
    d = BASIS.shape[1]
    gram, rhs, rooms, decisions = np.zeros((d, d)), np.zeros(d), 0, 0
    for x, y in observations:
        if len(y):
            gram += x.T@x/len(y)
            rhs += x.T@y/len(y)
            rooms += 1
            decisions += len(y)
    if not rooms:
        raise ValueError('No recorder-seat positioning decisions to fit')
    change = np.linalg.solve(gram/rooms + .025*np.eye(d), rhs/rooms)
    delta = np.clip(BASIS@change, -.40, .40)
    policy = PositionPolicy(prior.weights + .35*(previous.weights-prior.weights) + .80*delta)
    return policy, dict(rooms=rooms, decisions=decisions, coefficients=change.tolist())


def _room(task):
    game, group, reference, seed_tag, policies, exploratory = task
    seed = int.from_bytes(sha256(f'{seed_tag}/{group}'.encode()).digest()[:4], 'big')
    side, slot = reference['owner_slot']
    scores, values = {}, None
    spawn_source = 'recorded' if 'countdown' in reference else 'standard'
    with matched_resources(game, reference, 'recorded', spawn_source) as (resources, _):
        evidence = resources.spawn_evidence[str(side)]['source'] if resources.spawn_evidence else 'standard'
        family = map_family(game, resources.resources[0])
        for name, weights in policies:
            policy = PositionPolicy(weights) if weights is not None else None
            sampler = SeatReturns(seed ^ 0x34DF915F) if name == exploratory else None

            def configure(director, team):
                ids = {e for e, seat in director.arena.spawn_slots.items() if seat == (team, slot)}
                if len(ids) != 1:
                    raise ValueError('Recorder slot did not identify exactly one game actor')
                director.arena.training_bots[next(iter(ids))].set_difficulty('hard')
                if policy is not None:
                    policy.attach(director, team, entities=ids)
                    director.position_orders.training = sampler

            result = run_match(game, resources, seed, 7, learned_team=side, learned_slot=slot,
                               configure=configure, per_slot=True, validate_mirror=False)
            scores[name] = score(result, side, slot)
            if sampler is not None:
                values = sampler.training_values(scores[name], scores['stock'])
    return dict(group=group, map=reference['map'], map_family=family, seed_group=seed_tag, friendly_spawns=evidence,
                scores=scores), values


def map_family(game, spec):
    relative = Path(spec.geometry_path).resolve().relative_to(Path(game).resolve()).as_posix()
    return sha256(relative.encode()).hexdigest()


def batch(game, cases, seeds, arms, exploratory, workers):
    tasks = [(game, group, ref, tag, arms, exploratory) for group, ref in cases for tag in seeds]
    if workers == 1:
        results = list(map(_room, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futures = [pool.submit(_room, task) for task in tasks]
            results = [future.result() for future in as_completed(futures)]
    results.sort(key=lambda value: (value[0]['group'], value[0]['seed_group']))
    return [r for r, _ in results], [values for _, values in results if values is not None]


def compare(rows, arm, reference='stock'):
    """Pool seeds and weather aliases by the verified game geometry before the paired test."""
    if not rows:
        raise ValueError('Expected paired game results')
    physical = all('map_family' in r for r in rows)
    key_field = 'map_family' if physical else 'map'
    names = {}
    for row in rows:
        names.setdefault(row[key_field], set()).add(row['map'])
    metrics, clusters = {}, {}
    for key in OUTCOMES:
        differences = {}
        for row in rows:
            scores = row['scores']
            differences.setdefault(row[key_field], []).append(scores[arm][key]-scores[reference][key])
        clusters[key] = {' / '.join(sorted(names[family])): float(np.mean(x))
                         for family, x in differences.items()}
        metrics[key] = float(np.mean(list(clusters[key].values())))
    values = np.array(list(clusters['damage_per_hp'].values()))
    if len(values) > 16:
        # A frozen Monte Carlo sign sample keeps the computation bounded for larger collections.
        signs = np.random.default_rng(20291).choice((-1, 1), size=(65536, len(values)))
        p_value = (1+int(((signs@values) >= values.sum()-1e-12).sum()))/(1+len(signs))
    else:
        signs = np.array(list(product((-1, 1), repeat=len(values))))
        p_value = float(np.mean((signs@values) >= values.sum()-1e-12))
    return dict(paired_mean=metrics, map_differences=clusters['damage_per_hp'],
                clustering='physical_game_geometry' if physical else 'map_key',
                positive_maps=int((values > 0).sum()), maps=len(values), p_one_sided=p_value)


def _write(directory, name, value):
    raw = (json.dumps(value, allow_nan=False, indent=2)+'\n').encode()
    atomic_write(directory/name, raw)


def provenance(cases):
    """Bind the private, slot-ordered input evidence without publishing loadouts or trajectories."""
    rows = sorted(cases, key=lambda item: item[0])
    normalized = json.dumps(rows, sort_keys=True, allow_nan=False, separators=(',', ':'),
                            default=bytes.hex).encode()
    return dict(format='solbreaker-seat-position-experiment-v1',
                configurations_sha256=sha256(normalized).hexdigest(),
                learning_seeds=[list(pair) for pair in FIT_SEEDS],
                tuning_seeds=list(TUNE_SEEDS), confirmation_seeds=list(CONFIRM_SEEDS),
                transfer_maps=list(TRANSFER_MAPS), transfer_seeds=list(TRANSFER_SEEDS),
                room_minutes=7, preset='hard', other_seats='normal',
                seed_rule='first four SHA256(seed_tag/group) bytes, big endian')


def validate_run(output, cases, fingerprints, raw):
    receipt = json.loads((output/'provenance.json').read_bytes())
    if receipt != provenance(cases):
        raise ValueError('Original rosters, starting positions or simulator schedule changed')
    protocol = json.loads((output/'protocol.json').read_bytes())
    if (protocol['inputs'] != fingerprints or protocol['fit'] != receipt['learning_seeds']
            or protocol['tune'] != receipt['tuning_seeds']
            or protocol['confirmation'] != receipt['confirmation_seeds']):
        raise ValueError('Original training protocol differs from the requested data')
    freeze = json.loads((output/'freeze.json').read_bytes())
    if freeze['priors'] != fingerprints or sha256(raw).hexdigest() != freeze['model_sha256']:
        raise ValueError('Frozen model and training inputs must match the original run')
    for name, tags in [('fit_1', FIT_SEEDS[0]), ('fit_2', FIT_SEEDS[1]), ('tuning', TUNE_SEEDS)]:
        rows = json.loads((output/(name+'-rooms.json')).read_bytes())
        expected = sorted((group, ref['map'], tag) for group, ref in cases for tag in tags)
        if sorted((r['group'], r['map'], r['seed_group']) for r in rows) != expected:
            raise ValueError('Original simulator receipts do not cover the declared room seeds')
    return freeze


def passed(comparison):
    paired = comparison['paired_mean']
    return paired['damage_per_hp'] > 0 and comparison['p_one_sided'] <= .05 and paired['result'] >= 0


def confirmation_report(game, cases, imitation, workers, output, freeze, checks, protocol, *, initialization_rooms=None):
    """Separate evidence for the frozen artifact from evidence for an outcome-trained increment."""
    refs = {arm:compare(checks, 'candidate', arm) for arm in ('stock', 'first_model')}
    deployment = all(passed(result) for result in refs.values())
    prior = symmetric_prior(imitation)
    identical = sha256(prior.to_bytes()).hexdigest() == freeze['model_sha256']
    incremental = None
    if identical:
        # Comparing identical bytes to themselves adds no uncertainty or new simulator information.
        incremental = dict(status='identical_to_initialization', comparison=compare(checks, 'candidate','candidate'),
                           improvement_supported=False)
    elif deployment:
        if initialization_rooms is None:
            prior_rows, _ = batch(game, cases, CONFIRM_SEEDS, [('unchanged_initialization', prior.weights)],
                                  None, workers)
            _write(output, 'supplementary-initialization-rooms.json', prior_rows)
        else:
            prior_rows = initialization_rooms()
        by_pair = {(row['group'],row['seed_group']):row for row in prior_rows}
        additions = []
        for row in checks:
            other = by_pair.pop((row['group'],row['seed_group']))
            if row['map'] != other['map'] or row['friendly_spawns'] != other['friendly_spawns']:
                raise ValueError('Supplementary initialization comparison used different room settings')
            additions.append(dict(row, scores={**row['scores'],**other['scores']}))
        if by_pair:
            raise ValueError('Supplementary initialization arm contains unpaired rooms')
        contrast = compare(additions, 'candidate', 'unchanged_initialization')
        incremental = dict(status='supplementary_paired_confirmation', comparison=contrast,
                           improvement_supported=passed(contrast))
    else:
        incremental = dict(status='not_measured_primary_gate_failed', improvement_supported=None)
    return dict(schema='solbreaker-seat-position-v1', model_sha256=freeze['model_sha256'],
                input_sha256=freeze['priors'], protocol=protocol, freeze=freeze, confirmation=refs,
                recommended=deployment, outcome_learning=incremental)


def transfer(game, cases, imitation, workers, output, fingerprints):
    """Evaluate a frozen recorder-seat model with the same rosters on three unobserved game maps."""
    if len(cases) < len(TRANSFER_MAPS):
        raise ValueError('Three-map transfer requires at least three distinct reconstructed rooms')
    with experiment_lock(output):
        _transfer(game, cases, imitation, workers, output, fingerprints)


def _transfer(game, cases, imitation, workers, output, fingerprints):
    from .map_catalog import load_map_spec
    raw = (output/'seat-position-policy.json').read_bytes()
    freeze = validate_run(output, cases, fingerprints, raw)
    checks = json.loads((output/'confirmation-rooms.json').read_bytes())
    expected = sorted((group, ref['map'], tag) for group, ref in cases for tag in CONFIRM_SEEDS)
    if sorted((r['group'], r['map'], r['seed_group']) for r in checks) != expected:
        raise ValueError('Original confirmation rooms do not cover the declared seed schedule')
    # Annotate old receipts with their installed geometry before computing map-level evidence.
    geometry = {key:map_family(game, load_map_spec(game, key)) for key in {r['map'] for r in checks}}
    for row in checks:
        if row.setdefault('map_family',geometry[row['map']]) != geometry[row['map']]:
            raise ValueError('Physical geometry differs from the frozen confirmation receipt')
    report = json.loads((output/'seat-position-report.json').read_bytes())
    if 'outcome_learning' not in report:
        protocol = json.loads((output/'protocol.json').read_bytes())
        report = confirmation_report(game, cases, imitation, workers, output, freeze, checks, protocol)
        report['model_origins'] = json.loads((output/'model-origins.json').read_bytes())
        _write(output,'seat-position-report.json',report)
    # A weather variant of a replay map cannot be used as an unseen arena.
    known = [ref['map'] for _, ref in cases]
    families = {Path(load_map_spec(game, key).geometry_path).resolve() for key in known}
    choices = []
    for key in TRANSFER_MAPS:
        spec = load_map_spec(game, key)
        geometry = Path(spec.geometry_path).resolve()
        if geometry in families or min(map(len, spec.team_spawns)) < 7 or spec.capture_point is None:
            raise ValueError('Transfer requires three disjoint, full Encounter map families')
        choices.append(key)
        families.add(geometry)
    swapped = []
    for i, (group, ref) in enumerate(sorted(cases, key=lambda row: row[0])):
        copy = {k:v for k, v in ref.items() if k != 'countdown'}
        copy['map'] = choices[i % len(choices)]
        swapped.append((group, copy))
    candidate = PositionPolicy.from_bytes(raw)
    rows, _ = batch(game, swapped, TRANSFER_SEEDS, [('stock',None),('candidate',candidate.weights)],
                    None, workers)
    report = dict(model_sha256=freeze['model_sha256'], maps=choices, seeds=TRANSFER_SEEDS,
                  inference='Descriptive transfer across three physical map families; minimum exact one-sided p is 0.125.',
                  comparisons=compare(rows,'candidate'), rooms=rows)
    _write(output, 'transfer.json', report)
    print('Completed the three-map geometry transfer check', flush=True)


def _bytes(doc):
    return (json.dumps(doc, allow_nan=False, sort_keys=True, indent=2)+'\n').encode()


def _inputs_equal(path, expected):
    if path.is_file() and json.loads(path.read_bytes()) != json.loads(_bytes(expected)):
        raise ValueError('Existing experiment input differs: '+path.name)
    if not path.exists():
        _write(path.parent, path.name, expected)


def _check_pairs(rows, cases, tags, arms):
    expected = sorted((g, ref['map'], t) for g, ref in cases for t in tags)
    actual = sorted((r['group'], r['map'], r['seed_group']) for r in rows)
    if actual != expected or any(set(r['scores']) != set(arms) for r in rows):
        raise ValueError('Saved phase does not cover the declared room, seed and controller pairs')


def _stage(output, name, signature, files, compute):
    """The receipt is published last. A worker or host exit before that point only repeats this phase."""
    receipt_file = output/(name+'-phase.json')
    if receipt_file.exists():
        receipt = json.loads(receipt_file.read_bytes())
        if receipt.get('signature') != signature or set(receipt.get('artifacts', {})) != set(files):
            raise ValueError('Checkpoint inputs differ for '+name)
        if all((output/file).is_file() for file in files):
            bodies = [(output/file).read_bytes() for file in files]
            if any(sha256(raw).hexdigest() != receipt['artifacts'][file]
                   for raw, file in zip(bodies, files, strict=True)):
                raise ValueError('Completed checkpoint changed for '+name)
            print('Reusing verified '+name+' checkpoint', flush=True)
            return bodies
    bodies = compute()
    digests = {}
    for file, raw in zip(files, bodies, strict=True):
        atomic_write(output/file, raw)
        digests[file] = sha256(raw).hexdigest()
    _write(output, receipt_file.name, dict(signature=signature, artifacts=digests))
    return bodies


def _experiment(game, cases, imitation, reference, workers, output, fingerprints, origins):
    configuration = provenance(cases)
    _inputs_equal(output / 'provenance.json', configuration)
    origins_path = output / 'model-origins.json'
    if not origins_path.exists():
        _write(output, origins_path.name, origins or {
            'imitation': 'external_checkpoint_unverified',
            'first_model': 'external_checkpoint_unverified',
        })
    original_origins = json.loads(origins_path.read_bytes())
    protocol = dict(
        rooms=len(cases), fit=FIT_SEEDS, tune=TUNE_SEEDS, confirmation=CONFIRM_SEEDS,
        maps=sorted({ref['map'] for _, ref in cases}), inputs=fingerprints,
        criteria=('Positive paired hard-seat damage/HP with one-sided map sign-flip p<=0.05; '
                  'nonnegative team result. Compare the final artifact with both stock and the frozen prior.'),
        preset='hard recorder and 13 normal stock controllers',
    )
    _inputs_equal(output / 'protocol.json', protocol)
    experiment = sha256(_bytes([configuration, protocol, original_origins])).hexdigest()

    def signature(arms):
        models = {
            name: sha256(PositionPolicy(weights).to_bytes()).hexdigest() if weights is not None else None
            for name, weights in arms
        }
        return dict(experiment=experiment, models=models)

    def score_stage(name, tags, arms):
        arm_names = [label for label, _ in arms]

        def simulate():
            rows, _ = batch(game, cases, tags, arms, None, workers)
            _check_pairs(rows, cases, tags, arm_names)
            return [_bytes(rows)]

        bodies = _stage(output, name, signature(arms), [name + '-rooms.json'], simulate)
        rows = json.loads(bodies[0])
        _check_pairs(rows, cases, tags, arm_names)
        return rows

    prior = symmetric_prior(imitation)
    candidates = {'regularized_prior': prior}
    previous = prior
    fits = []
    for index, seeds in enumerate(FIT_SEEDS, 1):
        name = f'fit_{index}'
        arms = [('stock', None), ('explore', previous.weights)]

        def simulate_fit():
            rows, observations = batch(game, cases, seeds, arms, 'explore', workers)
            _check_pairs(rows, cases, seeds, ['stock', 'explore'])
            policy, stats = fit(prior, previous, observations)
            return [_bytes(rows), policy.to_bytes(), _bytes(stats)]

        files = [name + '-rooms.json', name + '.json', name + '-stats.json']
        bodies = _stage(output, name, signature(arms), files, simulate_fit)
        _check_pairs(json.loads(bodies[0]), cases, seeds, ['stock', 'explore'])
        previous = PositionPolicy.from_bytes(bodies[1])
        stats = json.loads(bodies[2])
        fits.append(stats)
        candidates[name] = previous
        print(f"Update {index}: {stats['decisions']} positioning decisions in {stats['rooms']} training rooms",
              flush=True)

    arms = [('stock', None)] + [(name, candidate.weights) for name, candidate in candidates.items()]
    tuning = score_stage('tuning', TUNE_SEEDS, arms)
    development = {name: compare(tuning, name) for name in candidates}

    def tuning_utility(name):
        scores = development[name]['paired_mean']
        return scores['damage_per_hp'] + .20 * scores['result']

    # Ties retain the earlier checkpoint in insertion order.
    selected = max(candidates, key=tuning_utility)
    model = candidates[selected]
    raw = model.to_bytes()
    atomic_write(output / 'seat-position-policy.json', raw)
    freeze = dict(model_sha256=sha256(raw).hexdigest(), selected=selected, priors=fingerprints,
                  input_sha256=fingerprints, fit=fits, tuning=development)
    _write(output, 'freeze.json', freeze)
    print(f"Frozen {selected}: {freeze['model_sha256']}", flush=True)
    checks = score_stage('confirmation', CONFIRM_SEEDS, [
        ('stock', None), ('first_model', reference.weights), ('candidate', model.weights),
    ])

    def unchanged_initialization():
        return score_stage('supplementary-initialization', CONFIRM_SEEDS,
                           [('unchanged_initialization', prior.weights)])

    report = confirmation_report(game, cases, imitation, workers, output, freeze, checks, protocol,
                                 initialization_rooms=unchanged_initialization)
    report['model_origins'] = original_origins
    completion = dict(experiment=experiment, model=freeze['model_sha256'],
                      confirmation=sha256(_bytes(checks)).hexdigest())
    _stage(output, 'complete', completion, ['seat-position-report.json'], lambda: [_bytes(report)])
    print(f"Confirmation completed; deployment criterion met: {report['recommended']}", flush=True)


@contextmanager
def experiment_lock(output):
    from .map_cache import _try_lock
    lock = output / '.seat-position-training.lock'
    if lock.is_symlink():
        raise ValueError('Invalid training lock')
    lease = _try_lock(lock)
    if lease is None:
        raise ValueError('Another process is using this training experiment')
    with lease:
        yield lock


def train(game, cases, imitation, reference, workers, output, fingerprints, *, origins=None, resume=False):
    if len(cases) < 2:
        raise ValueError('Select multiple reconstructed training rooms')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with experiment_lock(output) as lock:
        if any(path != lock for path in output.iterdir()):
            if not resume:
                raise ValueError('Training output exists. Choose another directory or use --resume')
            if not (output / 'provenance.json').is_file():
                raise ValueError('Existing directory has no recorder-seat training provenance')
        _experiment(game, cases, imitation, reference, workers, output, fingerprints, origins)


def model_origins(fingerprints, reconstructed, receipt=None):
    origins = dict(imitation='reconstructed_train_only' if reconstructed else 'external_checkpoint_unverified',
                   first_model='external_checkpoint_unverified')
    if receipt is not None:
        report = json.loads(receipt)
        if (report.get('model_sha256') != fingerprints['first_model']
                or report.get('input_sha256',{}).get('split_report') != fingerprints['split_report']
                or not report.get('development')
                or report['development'][0].get('model_sha256') != fingerprints['imitation']):
            raise ValueError('Prior training report differs from the frozen models or group split')
        origins.update(first_model='matched_first_training_report',
                       imitation=('reconstructed_train_only_and_matched_first_training_report' if reconstructed
                                  else 'matched_imitation_checkpoint_in_first_training_report'),
                       first_training_report_sha256=sha256(receipt).hexdigest())
    return origins


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('game', 'inputs', 'report', 'reference', 'output-dir'):
        parser.add_argument('--'+key, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--imitation', type=Path, help='A separately saved pure imitation checkpoint')
    source.add_argument('--trajectories', type=Path, help='Anonymous owner trajectories used by the first trainer')
    parser.add_argument('--team-activity', type=Path, help='First trainer team observations, required with --trajectories')
    parser.add_argument('--reference-report', type=Path,
                        help='Verify both model fingerprints and the replay split in the prior position-training.json')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--resume', action='store_true', help='Verify and reuse completed phases in an interrupted run')
    parser.add_argument('--transfer-only', action='store_true', help='Check a frozen run on additional map geometries')
    args = parser.parse_args(argv)
    if args.resume and args.transfer_only:
        parser.error('Choose either --resume or --transfer-only')
    if not 1 <= args.workers <= 32:
        parser.error('Choose 1 to 32 simulation workers')
    if bool(args.trajectories) != bool(args.team_activity):
        parser.error('Supply --trajectories and --team-activity together')
    game = resolve_resource_root(args.game)
    inputs = (args.inputs, args.report, args.imitation, args.reference,
              args.trajectories, args.team_activity, args.reference_report)
    with stable_training_sources(inputs) as sources:
        manifest, split_raw = (p.read_bytes() for p in sources[:2])
        entries = json.loads(manifest)
        if not isinstance(entries, list) or not entries or not all(isinstance(p, str) and p for p in entries):
            raise ValueError('Expected a JSON array of recorded game paths')
        paths = [args.inputs.parent/Path(p).expanduser() for p in entries]
        split = json.loads(split_raw)['split']
        hashes = {'split_report': sha256(split_raw).hexdigest()}
        with sources[3].open('rb') as stream:
            raw = stream.read(65537)
        reference = PositionPolicy.from_bytes(raw)
        hashes['first_model'] = sha256(raw).hexdigest()
        if args.imitation:
            with sources[2].open('rb') as stream:
                prior_raw = stream.read(65537)
            imitation = PositionPolicy.from_bytes(prior_raw)
        else:
            trajectories, activity = (json.loads(p.read_bytes()) for p in sources[4:6])
        receipt = sources[6].read_bytes() if sources[6] else None
    if args.trajectories:
        from .train_bot_position import imitate
        imitation, info = imitate(game, trajectories, activity, split)
        prior_raw = imitation.to_bytes()
        print(f"Reconstructed the imitation prior from {info['examples']} observed movement windows", flush=True)
    hashes['imitation'] = sha256(prior_raw).hexdigest()
    origins = model_origins(hashes, bool(args.trajectories), receipt)
    from .bot_training_cli import _check_outputs
    names = ['.seat-position-training.lock', 'protocol.json','provenance.json','model-origins.json',
             'freeze.json','seat-position-policy.json','seat-position-report.json',
             'transfer.json','complete-phase.json']
    for phase in ('fit_1','fit_2','tuning','confirmation','supplementary-initialization'):
        names.extend([phase+'-phase.json',phase+'-rooms.json'])
        if phase.startswith('fit_'):
            names.extend([phase+'.json',phase+'-stats.json'])
    _check_outputs([args.output_dir/name for name in names],(*inputs,*paths))
    cases = read_training_cases(paths, split)
    print(f'Reconstructed {len(cases)} training rooms; preparing native simulations', flush=True)
    if args.transfer_only:
        transfer(game, cases, imitation, args.workers, args.output_dir, hashes)
    else:
        train(game, cases, imitation, reference, args.workers, args.output_dir, hashes, origins=origins, resume=args.resume)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
