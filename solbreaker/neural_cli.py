"""Offline neural training, evaluation and hardware benchmarks."""

from pathlib import Path


def register(commands):
    neural = commands.add_parser('neural', help='Train or evaluate the offline recurrent Encounter policy')
    subs = neural.add_subparsers(dest='operation', required=True)
    for name in ('train', 'resume', 'benchmark-native'):
        p = subs.add_parser(
            name,
            help={
                'train': 'Start a new run',
                'resume': 'Continue a saved run',
                'benchmark-native': 'Time a fixed native training workload',
            }[name],
        )
        p.add_argument('--game', required=True, type=Path)
        p.add_argument('--run', required=True, type=Path)
        p.add_argument('--workers', type=int, default=1)
        if name != 'benchmark-native':
            p.add_argument('--combat-controller', choices=('stock', 'supplies'),
                           help='Combat controls for movement policies. New runs default to supplies; resume uses the saved setting.')
            p.add_argument(
                '--matches', type=int, help='Absolute training match target. Omit to run until interrupted.'
            )
        p.add_argument('--device', choices=('cpu', 'mps', 'cuda'))
        if name != 'resume':
            p.add_argument(
                '--baselines-from', type=Path, help='Use the exact incumbent assets in a saved run'
            )
            p.add_argument('--position', type=Path)
            p.add_argument('--capture-routes', type=Path)
        if name == 'train':
            p.add_argument('--search-curriculum', action='store_true', default=None,
                           help='Fade a small public map discovery and first-contact reward over 1,024 games.')
            p.add_argument('--seed', type=int)
            p.add_argument('--maps', nargs='+')
            p.add_argument('--games-per-update', type=int)
            p.add_argument('--learning-rate', type=float, help='Adam learning rate for a new run')
            p.add_argument('--frozen-neural-opponent', choices=('greedy', 'sample'),
                           help='Choose how frozen neural opponents act. The learner samples in both modes (default: sample).')
            p.add_argument('--initial-policy', type=Path)
            p.add_argument('--gamma', type=float, help='Discount per policy decision, 0 to 1 (default 0.99)')
            p.add_argument(
                '--gae-lambda', type=float,
                help='Generalized advantage trace decay, 0 to 1 (default 0.95). Use 1 with --gamma 1 for full-episode credit.',
            )
    for name, help_text in (
        ('status', 'Read committed outcomes and cumulative timings'),
        ('stop', 'Ask a detached trainer to stop after its current update'),
    ):
        p = subs.add_parser(name, help=help_text)
        p.add_argument('--run', required=True, type=Path)
    p = subs.add_parser('export-batch', help='Copy a stopped run’s last numeric batch for another computer')
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p = subs.add_parser(
        'benchmark-update', help='Time the last committed PPO update on a portable saved batch'
    )
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--output', type=Path)
    p = subs.add_parser('evaluate', help='Play matched Tier X blocks and fit stock-anchored Elo')
    for name in ('game', 'run', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--maps', nargs='+', default=['holland', 'lagoon', 'plant'])
    p.add_argument('--seed', type=int, default=719384)
    p.add_argument('--blocks', type=int)
    p.add_argument('--combat-controller', choices=('stock', 'supplies'),
                   help='Evaluate using these combat controls. Omit to use the trained setting.')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument(
        '--arms',
        nargs='+',
        choices=('incumbent', 'scripted', 'initial', 'trained'),
        default=['incumbent', 'scripted', 'initial', 'trained'],
    )
    p = subs.add_parser(
        'warm-start', help='Imitate trustworthy opening movement from local human replay tracks'
    )
    for name in ('game', 'data-dir', 'output'):
        p.add_argument('--' + name, type=Path, required=True)


def dispatch(args):
    from importlib.util import find_spec

    if args.operation not in ('status', 'stop', 'export-batch') and find_spec('torch') is None:
        raise ValueError(
            "Install the optional PyTorch dependency in this environment with pip install -e '.[neural]'"
        )
    from .resource_source import resolve_resource_root
    from .bot_elo_series import _save

    if args.operation == 'warm-start':
        from .neural_imitation import warm_start

        result = warm_start(resolve_resource_root(args.game), args.data_dir, args.output)
        return {k: v for k, v in result.items() if k != 'labels'}
    if args.operation == 'evaluate':
        from .neural_evaluation import evaluate

        return evaluate(
            resolve_resource_root(args.game),
            args.run,
            args.output,
            maps=args.maps,
            seed=args.seed,
            blocks=args.blocks,
            workers=args.workers,
            arms=args.arms,
            combat_controller=args.combat_controller,
        )
    if args.operation == 'status':
        from .neural_benchmark import training_status

        return training_status(args.run)
    if args.operation == 'stop':
        from .neural_training import request_stop

        return request_stop(args.run)
    if args.operation == 'export-batch':
        from .neural_benchmark import export_batch

        return export_batch(args.run, args.output)
    if args.operation == 'benchmark-update':
        from .neural_benchmark import benchmark_update

        report = benchmark_update(args.run, device=args.device, repeats=args.repeats)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            _save(args.output, report)
        return report
    from .neural_training import train, read_checkpoint

    benchmark_initial = None
    if getattr(args, 'baselines_from', None):
        if args.position or args.capture_routes:
            raise ValueError('Supply either a saved baseline run or both individual assets')
        state = read_checkpoint(args.baselines_from)
        args.position = args.baselines_from / state['position']
        args.capture_routes = args.baselines_from / state['capture_routes']
        benchmark_initial = args.baselines_from / state['opponents'][0]
    if args.operation == 'benchmark-native':
        from .neural_benchmark import benchmark_native

        return benchmark_native(
            args.game,
            args.run,
            workers=args.workers,
            device=args.device or 'cpu',
            position=args.position,
            capture_routes=args.capture_routes,
            initial_policy=benchmark_initial,
        )
    opts = dict(matches=args.matches, workers=args.workers, device=args.device,
                combat_controller=args.combat_controller)
    if args.operation == 'train':
        opts.update(
            seed=args.seed,
            maps=args.maps,
            games_per_update=args.games_per_update,
            learning_rate=args.learning_rate,
            frozen_neural_opponent=args.frozen_neural_opponent,
            initial_policy=args.initial_policy,
            search_curriculum=args.search_curriculum,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            position_path=args.position,
            capture_route_path=args.capture_routes,
        )
    state = train(args.game, args.run, resume=args.operation == 'resume', **opts)
    from .neural_training import combat_controller
    return dict(combat_controller=combat_controller(state['configuration']),
                **{k: state[k] for k in ('matches', 'updates', 'model', 'outcomes', 'last_batch')})
