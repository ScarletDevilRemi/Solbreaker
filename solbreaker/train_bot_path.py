"""Learn an Encounter positioning model from the paths of replay recorders."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np

from .bot_macro import PublicMap
from .bot_position_policy import PositionPolicy, WIDTH
from .bot_training_cli import _check_outputs
from .bot_training_output import stable_training_sources
from .map_catalog import load_map_spec
from .resource_source import resolve_resource_root
from .terrain import MapTerrain
from .train_bot_position import recorded_destinations


def _route_error(sample, label):
    offsets = sample.future_path - sample.position
    travel = np.linalg.norm(offsets, axis=1)
    directions = sample.destinations - sample.position
    distance = np.maximum(1e-6, np.linalg.norm(directions, axis=1))
    progress = np.minimum(1., travel[:, None] / distance)
    errors = np.linalg.norm(directions * progress[:, :, None] - offsets[:, None, :], axis=2)
    normalized = errors / np.maximum(12., travel[:, None])
    return normalized[-1] if label == 'endpoint' else normalized.mean(axis=0)


def fit(game, trajectories, *, split=None, hold_out=(), label='path'):
    """Fit each game with equal weight. A held map excludes every alias of its geometry."""
    if label not in ('path', 'endpoint') or split is not None and hold_out:
        raise ValueError('Choose one label and one training partition')
    if (not isinstance(trajectories, dict) or trajectories.get('schema') != 1
            or not isinstance(trajectories.get('matches'), list)):
        raise ValueError('Expected a version-one recorder trajectory document')
    records = trajectories['matches']
    by_group = {r['id']: r for r in records}
    if (not records or len(by_group) != len(records)
            or not all(isinstance(k, str) and k for k in by_group)):
        raise ValueError('Expected unique recorder group identifiers')
    groups = set(by_group)
    if split is not None:
        for key in ('train', 'tune', 'test'):
            if not isinstance(split[key], list):
                raise ValueError('Expected a list for each training partition')
        ids = [g for key in ('train', 'tune', 'test') for g in split[key]]
        if len(set(ids)) != len(ids) or set(ids) != groups:
            raise ValueError('Trajectory groups must match the disjoint training partitions')
        groups = set(split['train'])

    maps = {by_group[g]['map'] for g in groups}
    specs = {key: load_map_spec(game, key) for key in maps.union(hold_out)}
    if hold_out:
        files = {key: Path(spec.geometry_path).resolve() for key, spec in specs.items()}
        families = {}
        for path in set(files.values()):
            with path.open('rb') as stream:
                families[path] = file_digest(stream, 'sha256').digest()
        held = {families[files[key]] for key in hold_out}
        if not held <= {families[files[key]] for key in maps}:
            raise ValueError('A held geometry is absent from the supplied trajectories')
        groups = {g for g in groups if families[files[by_group[g]['map']]] not in held}
    groups = sorted(groups)
    if not groups:
        raise ValueError('No recorder groups remain for training')

    gram, target = np.zeros((WIDTH, WIDTH)), np.zeros(WIDTH)
    counts = {}
    for group in groups:
        record = by_group[group]
        spec = specs[record['map']]
        if 'map_id' in record and record['map_id'] != spec.map_id:
            raise ValueError('Recorded map ID differs from the installed map')
        board = PublicMap.from_spec(spec, record['team'])
        # The recorder path is the only label. Shot times do not weight decisions.
        samples = list(recorded_destinations(dict(record, shots=[]), board, MapTerrain(game, spec),
                                             sample_path=True))
        if not samples:
            raise ValueError(f"No continuous moving windows on {record['map']}")
        counts[group] = len(samples)
        for sample in samples:
            features = sample.features - sample.features.mean(axis=0)
            error = _route_error(sample, label)
            # Six equivalent games retain the regularization of the original six-game experiment.
            weight = 6. / (len(groups) * len(samples) * len(features))
            gram += weight * (features.T @ features)
            target += weight * (features.T @ (error.mean() - error))
    weights = np.linalg.solve(gram + .025*np.eye(WIDTH), target)
    return PositionPolicy(weights), counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--trajectories', type=Path, required=True)
    partition = parser.add_mutually_exclusive_group(required=True)
    partition.add_argument('--split-report', type=Path, help='fit only the train groups in this bot-train report')
    partition.add_argument('--hold-out-map', nargs='+', help='exclude these maps and their geometry aliases')
    partition.add_argument('--all-games', action='store_true', help='fit a deployment model on every supplied game')
    parser.add_argument('--label', choices=('path', 'endpoint'), default='path')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        sources = [args.trajectories, args.split_report]
        _check_outputs([args.output], sources)
        with stable_training_sources(sources) as (recordings, report):
            data = recordings.read_bytes()
            split = json.loads(report.read_bytes())['split'] if report else None
            if report and not isinstance(split, dict):
                raise ValueError('Expected a split report with train, tune and test partitions')
        policy, counts = fit(resolve_resource_root(args.game), json.loads(data),
                             split=split, hold_out=args.hold_out_map or (), label=args.label)
        policy.save(args.output)
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError, np.linalg.LinAlgError) as error:
        parser.exit(2, f'Path training failed: {error}\n')
    print(json.dumps(dict(label=args.label, trajectory_sha256=sha256(data).hexdigest(),
                          model_sha256=sha256(policy.to_bytes()).hexdigest(), windows_by_group=counts)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
