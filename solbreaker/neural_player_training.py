"""Inspect, fit and evaluate the offline Blitz player-view imitation policy."""
import argparse
import json
from pathlib import Path

from .neural_player_view import iter_segments


def _inventory(path):
    from .neural_player_policy import HEADS

    counts = {key: 0 for key in HEADS}
    recordings = set()
    images = set()
    sources = {}
    frames = segments = 0
    for segment in iter_segments(path):
        recordings.add(segment['recording_id'])
        images.update(segment['frame_sha256'])
        source = segment['source']
        size = len(segment['time_ms'])
        sources[source] = sources.get(source, 0) + size
        frames += size
        segments += 1
        for key in counts:
            counts[key] += int(segment[key + '_valid'].sum())
    summary = dict(segments=segments, frames=frames, frames_by_source=sources,
                   observed_actions=counts, recording_ids=sorted(recordings))
    return summary, images


def inspect(path):
    return _inventory(path)[0]


def train(args):
    from .neural_player_policy import PlayerViewPolicy, evaluate, fit

    summary, images = _inventory(args.manifest)
    if args.validation:
        validation, validation_images = _inventory(args.validation)
        if set(summary['recording_ids']).intersection(validation['recording_ids']):
            raise ValueError('Training and validation share an original recording')
        if images & validation_images:
            raise ValueError('Training and validation share identical exported frames')
    if not any(summary['observed_actions'].values()):
        raise ValueError('Training requires synchronized action labels; this manifest contains none')
    if args.output.exists():
        raise ValueError('Choose a new output path for the fitted player-view checkpoint')
    model = (PlayerViewPolicy.load(args.initial, device=args.device) if args.initial
             else PlayerViewPolicy(seed=args.seed, device=args.device))
    history = fit(model, lambda: iter_segments(args.manifest), epochs=args.epochs, learning_rate=args.learning_rate)
    report = dict(actor_parameters=sum(p.numel() for p in model.parameters()), training=history[-1],
                  epochs=len(history), supervised_heads=model.supervised_heads,
                  training_recordings=summary['recording_ids'])
    if args.initial:
        from hashlib import sha256
        report['initial_weights_sha256'] = sha256(args.initial.read_bytes()).hexdigest()
    if args.validation:
        report['validation'] = evaluate(model, iter_segments(args.validation))
    model.save(args.output)
    return report


def main(argv=None):
    import torch
    from .neural_player_policy import PlayerViewPolicy, benchmark_inference, evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    view = commands.add_parser('inspect', help='verify frames and count available labels per action')
    fit_cmd = commands.add_parser('fit', help='fit an offline policy from synchronized actions')
    test = commands.add_parser('score', help='measure imitation error and per-head coverage')
    benchmark = commands.add_parser('benchmark', help='time inference on the first decoded clip')
    for command in (view, fit_cmd, test, benchmark):
        command.add_argument('--manifest', type=Path, required=True)
    for command in (fit_cmd, test, benchmark):
        command.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    benchmark.add_argument('--repeats', type=int, default=10)
    benchmark.add_argument('--weights', type=Path)
    fit_cmd.add_argument('--output', type=Path, required=True)
    fit_cmd.add_argument('--initial', type=Path, help='warm-start with existing player-view weights')
    fit_cmd.add_argument('--validation', type=Path, help='manifest from independent original recordings')
    fit_cmd.add_argument('--epochs', type=int, default=1)
    fit_cmd.add_argument('--seed', type=int, default=0)
    fit_cmd.add_argument('--learning-rate', type=float, default=.001)
    test.add_argument('--weights', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        torch.set_num_threads(1)
        if args.command == 'inspect':
            report = inspect(args.manifest)
        elif args.command == 'fit':
            report = train(args)
        elif args.command == 'benchmark':
            model = (PlayerViewPolicy.load(args.weights, device=args.device) if args.weights
                     else PlayerViewPolicy(device=args.device))
            report = benchmark_inference(model, next(iter_segments(args.manifest)), repeats=args.repeats)
        else:
            model = PlayerViewPolicy.load(args.weights, device=args.device)
            report = evaluate(model, iter_segments(args.manifest))
            report['supervised_heads'] = model.supervised_heads
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
