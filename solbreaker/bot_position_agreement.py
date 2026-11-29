"""Compare frozen minimap choices with the recorder's subsequent movement."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .bot_macro import PublicMap
from .bot_position_policy import PositionPolicy
from .bot_training_cli import _check_outputs
from .bot_training_output import stable_training_sources
from .connection import atomic_write
from .map_catalog import load_map_spec
from .resource_source import resolve_resource_root
from .terrain import MapTerrain
from .train_bot_position import PERIOD, recorded_destinations


def _errors(sample, policy):
    # Only observations available at the decision determine the direction
    # and travel budget. The future packet is read solely to score them.
    i = int(np.argmax(sample.features @ policy.weights))
    delta = sample.destinations[i] - sample.position
    previous = sample.previous_displacement
    length = np.linalg.norm(delta)
    projected = delta * min(1., np.linalg.norm(previous) / length) if length else delta
    actual = sample.future_position - sample.position
    return [float(np.linalg.norm(v - actual)) for v in (projected, previous, np.zeros(2))]


def compare(game, model, records, split):
    partitions = ('train', 'tune', 'test', 'independent') if 'independent' in split else ('train', 'tune', 'test')
    groups = {g: p for p in partitions for g in split[p]}
    if len(groups) != sum(len(split[p]) for p in partitions):
        raise ValueError('Duplicate replay group in the training split')
    rows = []
    seen = set()
    maps = {}
    for record in records['matches']:
        group = record['id']
        if group in seen or group not in groups:
            raise ValueError('Unexpected or duplicate recorder trajectory')
        seen.add(group)
        key = record['map']
        if key not in maps:
            spec = load_map_spec(game, key)
            maps[key] = spec, MapTerrain(game, spec)
        spec, terrain = maps[key]
        if 'map_id' in record and record['map_id'] != spec.map_id:
            raise ValueError('Recorded map identity differs from the selected installed geometry')
        board = PublicMap.from_spec(spec, record['team'])
        errors = [_errors(sample, model) for sample in recorded_destinations(record, board, terrain, include_stops=True)]
        columns = None
        if errors:
            columns = dict(zip(('position', 'constant_velocity', 'stationary'), np.mean(errors, axis=0).tolist()))
        rows.append(dict(group=group, partition=groups[group], map=record['map'], windows=len(errors), error_m=columns))
    if seen != set(groups):
        raise ValueError('Missing a recorder trajectory from the frozen split')
    summary = {}
    for partition in (*partitions, 'all'):
        subset = [r for r in rows if partition == 'all' or r['partition'] == partition]
        valid = [r for r in subset if r['windows']]
        if valid:
            summary[partition] = dict(matches=len(subset), scorable=len(valid), windows=sum(r['windows'] for r in valid),
                                      mean_match_error_m={k: mean(r['error_m'][k] for r in valid) for k in valid[0]['error_m']})
    return dict(schema=1, horizon_seconds=PERIOD, matches=rows, summary=summary,
                scope='Twelve-second owner endpoint errors on contiguous recorded movement, including stops. '
                      'The positioning ranker chooses among identifiable minimap destinations and uses only prior '
                      'travel distance for the forecast. The stock patrol order, navigation reachability and combat '
                      'override are unavailable in these recordings. These are conditional geometric forecasts. '
                      'Each scorable match has equal weight in its partition.')


def _verify_sources(proof, sources, prior):
    inputs = proof['input_sha256']
    if proof['model_sha256'] != sources['model'] or inputs['split_report'] != sources['split_report']:
        raise ValueError('Files differ from the frozen positioning model or split')
    if proof.get('schema') == 'solbreaker-seat-position-v1':
        if prior is None:
            raise ValueError('Supply the first training receipt with --prior-position-report')
        origins = proof['model_origins']
        if (not isinstance(origins, dict) or origins.get('first_model') != 'matched_first_training_report'
                or origins.get('first_training_report_sha256') != sources['prior_position_report']):
            raise ValueError('Recorder-seat training receipt does not bind this prior position report')
        from .train_bot_seat_position import model_origins
        # Validate the first model, imitation checkpoint and shared split.
        # Preserve the seat trainer's declared origin for an external checkpoint.
        model_origins(inputs, reconstructed=False, receipt=prior)
        inputs = json.loads(prior)['input_sha256']
    elif prior is not None:
        raise ValueError('--prior-position-report applies only to recorder-seat training receipts')
    if inputs['trajectories'] != sources['trajectories']:
        raise ValueError('Trajectories differ from the frozen positioning training inputs')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('game', 'model', 'position-report', 'trajectories', 'report', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--prior-position-report', type=Path,
                        help='First position-training.json bound by a recorder-seat training receipt')
    args = parser.parse_args(argv)
    inputs = (args.model, args.position_report, args.trajectories, args.report, args.prior_position_report)
    try:
        _check_outputs([args.output], inputs)
        with stable_training_sources(inputs) as files:
            with files[0].open('rb') as stream:
                raw = stream.read(65537)
            model = PositionPolicy.from_bytes(raw)
            provenance, tracks, original = [p.read_bytes() for p in files[1:4]]
            prior = files[4].read_bytes() if files[4] else None
        sources = dict(model=sha256(raw).hexdigest(), trajectories=sha256(tracks).hexdigest(),
                       split_report=sha256(original).hexdigest(), position_report=sha256(provenance).hexdigest())
        proof = json.loads(provenance)
        if prior is not None:
            sources['prior_position_report'] = sha256(prior).hexdigest()
        _verify_sources(proof, sources, prior)
        report = compare(resolve_resource_root(args.game), model, json.loads(tracks), json.loads(original)['split'])
        report['source_sha256'] = sources
        if prior is not None:
            report['model_origins'] = proof['model_origins']
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(args.output, (json.dumps(report, indent=2, allow_nan=False)+'\n').encode())
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report['summary'], indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
