"""Prepare, configure and run the Solbreaker server."""
import argparse
import asyncio
import json
import logging
from pathlib import Path

from . import __version__
from .bot_match_strategy import MatchStrategy
from .resource_source import VehicleCatalogError
from .setup_progress import cli_text, report_catalog_error


def main(argv=None):
    parser = argparse.ArgumentParser(prog='solbreaker', description='Solbreaker tank server')
    parser.add_argument('--version', action='version', version=f'Solbreaker {__version__}')
    commands = parser.add_subparsers(dest='command', required=True)
    from .neural_cli import register
    register(commands)
    init = commands.add_parser('init', help='Prepare fresh server state from owned game resources')
    init.add_argument('--game', type=Path, required=True)
    init.add_argument('--state', type=Path, default=Path('data'))
    init.add_argument('--http-port', type=int, default=18080)
    init.add_argument('--login-port', type=int, default=20016)
    init.add_argument('--vehicle', default='usa/M2_lt')
    init.add_argument('--username', default='admin@solbreaker.local')
    serve = commands.add_parser('serve', help='Run the headless game server')
    serve.add_argument('--version', action='version', version=f'Solbreaker {__version__}')
    serve.add_argument('--stop-on-stdin', action='store_true', help=argparse.SUPPRESS)
    serve.add_argument('--sandbox', action='store_true', help='Allow sandbox controls in every battle')
    serve.add_argument('--state', type=Path, default=Path('data'))
    serve.add_argument('--resource-client', type=Path, help='prepared full client to use for server resources')
    serve.add_argument('--log-file', type=Path)
    serve.add_argument('--diagnostic-log', nargs='?', const='auto', type=Path)
    serve.add_argument('--combat-roster-policy', type=Path,
                       help='frozen Blitz combat .policy.npz for bots in 7v7 Encounter training rooms')
    serve.add_argument('--combat-roster-side', choices=('both', '1', '2'),
                       help='which teams use the combat policy (default: both)')
    multiplayer = commands.add_parser('multiplayer-check', help='Exercise local multiplayer with two disposable accounts')
    multiplayer.add_argument('--state', type=Path, default=Path('data'), help='prepared server state (default: data)')
    multiplayer.add_argument('--output', type=Path, help='also save the JSON report to this file')
    train = commands.add_parser('bot-train', help='Train game bot policies from complete native Mac replays')
    train.add_argument('--inputs', required=True, type=Path, help='JSON array of local .wotbreplay paths')
    train.add_argument('--game', type=Path, help='installed game resources for terrain features')
    train.add_argument('--output-dir', required=True, type=Path, help='destination for models and evaluation reports')
    train.add_argument('--save-demonstrations', action='store_true',
                       help='also save anonymous recorder tracks and training-only ally openings for waypoint experiments')
    train.add_argument('--save-team-activity', action='store_true',
                       help='save full observed allied movement and confirmed firing times from training matches')
    gate = commands.add_parser('bot-train-gate', help='Fit a movement controller on paired development matches')
    gate.add_argument('--game', required=True, type=Path)
    gate.add_argument('--movement-policy', required=True, type=Path)
    gate.add_argument('--workers', type=int, default=1)
    gate.add_argument('--output-dir', required=True, type=Path)
    opening = commands.add_parser('bot-train-opening', help='Compare opening patrol choices in paired headless games')
    opening.add_argument('--game', required=True, type=Path)
    opening.add_argument('--workers', type=int, default=1)
    opening.add_argument('--training-objective', choices=('win-rate', 'elo-score'), default='win-rate',
                         help='prefer outright wins or maximize the chess score with half a point for draws')
    opening.add_argument('--output-dir', required=True, type=Path)
    routes = commands.add_parser('bot-train-capture-routes', help='Learn minimap routes from wins in native Encounter games')
    routes.add_argument('--game', required=True, type=Path)
    routes.add_argument('--maps', required=True, nargs='+', metavar='MAP')
    routes.add_argument('--seed', required=True, type=int)
    routes.add_argument('--blocks', type=int, help='map-and-seed opening blocks, default one per map')
    routes.add_argument('--position-policy', type=Path, help='positioning model for the demonstration team')
    routes.add_argument('--bot-match-strategy', choices=MatchStrategy.VARIANTS, default=MatchStrategy.WIN_SEEKING)
    routes.add_argument('--workers', type=int, default=1)
    routes.add_argument('--output', required=True, type=Path, help='destination for the learned route model')
    evaluate = commands.add_parser('bot-evaluate', help='Run paired headless matches with side-swapped bot policies')
    evaluate.add_argument('--game', required=True, type=Path, help='installed game resources or Mac app')
    serve.add_argument('--practice-fittings', action='store_true',
                       help='equip NPCs in regular local 7v7 practice rooms with compatible game items')
    for command in (serve, multiplayer, evaluate):
        command.add_argument('--movement-policy', type=Path, help='local learned movement model for training bots')
        command.add_argument('--movement-gate', type=Path, help='simulator-fitted gate for the matching movement model')
        command.add_argument('--target-policy', type=Path, help='local learned opponent-choice model for training bots')
        command.add_argument('--opening-policy', type=Path, help='simulator-selected opening patrol policy')
        command.add_argument('--position-policy', type=Path, help='learned minimap positioning model for training bots')
        command.add_argument('--capture-route-policy', type=Path, help='learned routes from successful Encounter captures')
    for command in (serve, multiplayer):
        command.add_argument('--bot-match-strategy', choices=MatchStrategy.VARIANTS,
                             help='use this Encounter strategy for training bots on both teams')
    evaluate.add_argument('--opponent-position-policy', type=Path,
                          help='use this local positioning model on the opposite team')
    evaluate.add_argument('--maps', nargs='+', metavar='MAP')
    evaluate.add_argument('--seeds', nargs='+', type=int, metavar='SEED')
    evaluate.add_argument('--minutes', type=int, default=7)
    evaluate.add_argument('--room-difficulty', choices=('normal', 'hard'), default='normal',
                          help='set the same built-in difficulty for both teams')
    evaluate.add_argument('--workers', type=int, default=1, help='number of maps to simulate concurrently')
    evaluate.add_argument('--output', type=Path, required=True, help='destination for the complete JSON report')
    benchmark = commands.add_parser('benchmark', help='Measure local server stability under scripted load')
    benchmark_source = benchmark.add_mutually_exclusive_group(required=True)
    benchmark_source.add_argument('--game', type=Path, help='path to the compatible Blitz files')
    benchmark_source.add_argument('--resource-client', type=Path, help='prepared full client to use for resources')
    benchmark.add_argument('--engine', choices=('owner', 'in-process'), default='owner', help='arena runtime (default: launcher owner profile)')
    benchmark.add_argument('--cold', action='store_true', help='start arenas while launcher map metadata is still warming')
    benchmark.add_argument('--diagnostic-dir', type=Path, help='record production timing traces to a new directory')
    benchmark.add_argument('--maps', default='rudniki', help='comma-separated map keys')
    benchmark.add_argument('--scenarios', default='solo,bots', help='comma-separated solo,bots,players')
    benchmark.add_argument('--arenas', default='1', help='comma-separated concurrent arena counts (1..16)')
    benchmark.add_argument('--input-pattern', choices=('burst', 'spread'), default='burst',
                           help='send controls together or evenly phase them across each 30 Hz interval')
    benchmark.add_argument('--tanks', default='auto', help='comma-separated even tank counts per arena (2..14), or auto')
    benchmark.add_argument('--seconds', type=int, default=30, help='seconds per measured run (5..3600)')
    benchmark.add_argument('--warmup', type=int, default=8, help='seconds per warmup (0..120)')
    benchmark.add_argument('--repeat', type=int, default=1, help='repetitions per case (1..10)')
    benchmark.add_argument('--seed', type=int, default=42)
    benchmark.add_argument('--vehicle', default='usa/A116_XM551')
    benchmark.add_argument('--output', type=Path, required=True, help='new JSON report file; HTML is written next to it')
    benchmark.add_argument('--stop-on-stdin', action='store_true', help=argparse.SUPPRESS)
    benchmark.add_argument('--work-dir', type=Path, help='existing folder for disposable state and caches')
    report = commands.add_parser('benchmark-report', help='Render an existing benchmark JSON report as offline HTML')
    report.add_argument('input', type=Path)
    report.add_argument('--output', type=Path, help='new HTML file (default: next to the JSON)')
    configure = commands.add_parser('configure-network', help='Apply a network TOML to idle state')
    configure.add_argument('--state', type=Path, default=Path('data'))
    configure.add_argument('--config', type=Path, required=True)
    lan = commands.add_parser('configure-lan', help='Share an idle server through a selected IPv4 network')
    lan.add_argument('--state', type=Path, default=Path('data'))
    lan.add_argument('--address', required=True)
    lan.add_argument('--subnet', required=True)
    identity = commands.add_parser('configure-server', help='Set the display name of an idle server')
    identity.add_argument('--state', type=Path, default=Path('data'))
    identity.add_argument('--name', required=True)
    export = commands.add_parser('export-connection', help='Export the public client connection profile')
    export.add_argument('--state', type=Path, default=Path('data'))
    export.add_argument('--output', type=Path, required=True)
    client = commands.add_parser('prepare-client-registration', help='Prepare native email, nickname and password registration')
    client.add_argument('--lab', type=Path, required=True)
    prepare_client = commands.add_parser('prepare-client', help='Prepare a separate client from owned game resources')
    prepare_client.add_argument('--game', type=Path, required=True)
    prepare_client.add_argument('--output', type=Path, required=True)
    preparation_profile = prepare_client.add_mutually_exclusive_group(required=True)
    preparation_profile.add_argument('--connection', type=Path)
    preparation_profile.add_argument('--url')
    prepare_client.add_argument('--windows', action='store_true')
    prepare_client.add_argument('--proton', type=Path)
    prepare_client.add_argument('--steam', type=Path)
    depot = commands.add_parser('manage-depot', help='Stage or clean up a verified Steam depot download')
    depot.add_argument('phase', choices=('stage', 'cleanup'))
    depot.add_argument('--receipt', type=Path, required=True)
    depot.add_argument('--resources', type=Path, required=True)
    depot.add_argument('--client', type=Path, required=True)
    depot.add_argument('--state', type=Path)
    connect = commands.add_parser('connect-client', help='Import a public server profile into an idle prepared client')
    connect.add_argument('--lab', type=Path, required=True)
    connect.add_argument('--connection', type=Path, required=True)
    t49 = commands.add_parser('restore-t49-textures', help='Restore T49 P textures from an owned Steam depot')
    t49.add_argument('--lab', type=Path, required=True)
    t49.add_argument('--source', type=Path, required=True)
    for mode in ('gui', 'tui'):
        interface = commands.add_parser(mode, help='Open the Solbreaker management interface')
        interface.add_argument('--config', type=Path, default=Path('runtime/manager.json'))
        interface.add_argument('--language', choices=('en', 'ru'), help='Launcher language (default: saved preference or English)')
    launch = commands.add_parser('launch-client', help='Launch an idle prepared client with its private profile')
    launch.add_argument('--lab', type=Path, required=True)
    launch_origin = launch.add_mutually_exclusive_group()
    launch_origin.add_argument('--connection', type=Path)
    launch_origin.add_argument('--url')
    launch.add_argument('--refresh-lan', action='store_true', help=argparse.SUPPRESS)
    launch.add_argument('--auto-login', action=argparse.BooleanOptionalAction, default=None)
    launch.add_argument('--windowed', action='store_true', help='Start the private Mac game in a normal window')
    launch.add_argument('--replay', type=Path, help='Open a .wotbreplay file')
    from .client_atmosphere import PRESETS
    launch.add_argument('--lighting', choices=PRESETS, help='Local lighting on supported maps')
    backup = commands.add_parser('backup-state', help='Back up offline accounts, progress and server keys')
    backup.add_argument('--state', type=Path, default=Path('data'))
    backup.add_argument('--output', type=Path, required=True)
    camouflage = commands.add_parser('camouflage', help='List or change paint with the server stopped')
    camouflage.add_argument('--state', type=Path, default=Path('data'))
    camouflage.add_argument('--account-id', type=int)
    target = camouflage.add_mutually_exclusive_group()
    target.add_argument('--vehicle', type=int, help='Garage inventory ID (defaults to selected tank)')
    target.add_argument('--vehicles', action='store_true', help='List garage inventory IDs')
    paint = camouflage.add_mutually_exclusive_group()
    paint.add_argument('--set', metavar='PAINT')
    paint.add_argument('--clear', action='store_true')
    importing = commands.add_parser('import-connection', help='Import a server connection file or fetch it by URL')
    importing.add_argument('--lab', type=Path, required=True)
    origin = importing.add_mutually_exclusive_group(required=True)
    origin.add_argument('--connection', type=Path)
    origin.add_argument('--url')
    args = parser.parse_args(argv)
    if args.command == 'camouflage' and args.vehicles and (args.set is not None or args.clear):
        camouflage.error('--vehicles cannot be combined with --set or --clear')
    try:
        if args.command == 'restore-t49-textures':
            from .platform_runtime import require_game_client
            require_game_client()
        if args.command in ('gui', 'tui'):
            try:
                if args.command == 'gui':
                    from .desktop import run
                else:
                    from .terminal import run
            except ImportError as error:
                parser.exit(1, f'Install interface dependencies with python tools/install_dependencies.py --profile {args.command}. {error}\n')
            return run(args.config, language=args.language)
        elif args.command == 'neural':
            from .neural_cli import dispatch
            result = dispatch(args)
        elif args.command == 'bot-train':
            from .bot_training_cli import train_from_replays
            result = train_from_replays(args.inputs, args.game, args.output_dir,
                                        save_demonstrations=args.save_demonstrations,
                                        save_team_activity=args.save_team_activity)
        elif args.command == 'bot-evaluate':
            from .bot_training_cli import evaluate_models
            result = evaluate_models(args)
        elif args.command == 'bot-train-gate':
            from .bot_training_cli import fit_gate
            result = fit_gate(args)
        elif args.command == 'bot-train-opening':
            from .bot_training_cli import fit_opening
            result = fit_opening(args)
        elif args.command == 'bot-train-capture-routes':
            from .bot_capture_training import train_routes
            result = train_routes(args)
        elif args.command == 'multiplayer-check':
            from .multiplayer_check import run
            from .bot_training_cli import serve_policies, _check_outputs
            paths = (args.movement_policy, args.target_policy, args.movement_gate, args.opening_policy, args.position_policy,
                     args.capture_route_policy)
            if args.output is not None:
                _check_outputs([args.output], paths)
            with serve_policies(*paths, match_strategy=args.bot_match_strategy):
                result = asyncio.run(run(args.state))
            if args.output is not None:
                from .connection import atomic_write
                atomic_write(args.output, (json.dumps(result, ensure_ascii=False, indent=2) + '\n').encode())
        elif args.command == 'benchmark':
            from .server_benchmark import run
            return run(args)
        elif args.command == 'benchmark-report':
            from .benchmark_report import convert
            print(f'Benchmark HTML: {convert(args.input, args.output)}')
            return
        elif args.command == 'launch-client':
            from .management_tasks import launch_client
            result = launch_client(args.lab, auto_login=args.auto_login,
                                   profile=args.connection, url=args.url, lighting=args.lighting,
                                   replay=args.replay, refresh_lan=args.refresh_lan, windowed=args.windowed)
            if result not in (0, 1):
                parser.exit(1, f'Client exited with code {result}\n')
            return
        elif args.command == 'backup-state':
            from .management_tasks import backup_state
            result = backup_state(args.state, args.output)
        elif args.command == 'camouflage':
            from .camouflage import configure
            result = configure(args.state, args.account_id, args.vehicle,
                               paint=args.set, clear=args.clear, vehicles=args.vehicles)
        elif args.command == 'import-connection':
            from .management_tasks import import_connection
            result = import_connection(args.lab, profile=args.connection, url=args.url)
        elif args.command == 'init':
            from .bootstrap import prepare
            result = prepare(args.game, args.state, http_port=args.http_port, login_port=args.login_port,
                             vehicle=args.vehicle, username=args.username)
        elif args.command == 'configure-lan':
            from .connection import configure_lan
            result = configure_lan(args.state, args.address, args.subnet)
        elif args.command == 'configure-server':
            from .server_identity import configure_name
            result = configure_name(args.state, args.name)
        elif args.command == 'configure-network':
            from .storage import account_access
            from .connection import configure_file
            with account_access(args.state/'private'):
                result = configure_file(args.state, args.config)
        elif args.command == 'export-connection':
            from .connection import export_connection
            result = export_connection(args.state, args.output)
        elif args.command == 'connect-client':
            from .management_tasks import import_connection
            result = import_connection(args.lab, profile=args.connection)
        elif args.command == 'restore-t49-textures':
            from .client_t49_textures import restore
            result = restore(args.lab, args.source)
        elif args.command == 'manage-depot':
            from . import managed_depot
            record = managed_depot.read_record(args.receipt)
            if record is None:
                raise ValueError('Результат проверки скачанного депота не найден.')
            if args.phase == 'stage':
                managed_depot.stage(record, args.resources)
            else:
                managed_depot.cleanup(record, args.resources, args.client.expanduser().resolve(), args.state)
                args.receipt.unlink(missing_ok=True)
            return
        elif args.command == 'prepare-client':
            from .client_setup import prepare
            import tempfile
            from .management_tasks import fetch_profile
            with tempfile.TemporaryDirectory(prefix='solbreaker-connection-') as temporary:
                profile = args.connection
                if args.url:
                    profile = Path(temporary)/'connection.json'
                    profile.write_bytes(fetch_profile(args.url))
                result = prepare(args.game, args.output, profile, windows=args.windows,
                                 proton=args.proton, steam=args.steam)
        elif args.command == 'prepare-client-registration':
            from .platform_runtime import native_macos_client
            if native_macos_client():
                from .macos_client import prepare_registration
                result = prepare_registration(args.lab)
            else:
                from .client_registration import install
                result = install(args.lab)
        else:
            handlers = [logging.StreamHandler()]
            if args.log_file:
                args.log_file.parent.mkdir(parents=True, exist_ok=True)
                handlers.append(logging.FileHandler(args.log_file, encoding='utf-8'))
            logging.basicConfig(level=logging.INFO, format='%(message)s', handlers=handlers, force=True)
            from . import diagnostics
            from .server import serve_cli
            from .bot_training_cli import serve_combat_roster, serve_policies
            try:
                path = diagnostics.directory(args.state.resolve(), args.diagnostic_log)
                if path is not None:
                    diagnostics.install(path)
                with (
                    serve_policies(args.movement_policy, args.target_policy, args.movement_gate,
                                   args.opening_policy, args.position_policy, args.capture_route_policy,
                                   match_strategy=args.bot_match_strategy, practice_fittings=args.practice_fittings),
                    serve_combat_roster(args.combat_roster_policy, args.combat_roster_side),
                ):
                    asyncio.run(serve_cli(args.state.resolve(), stop_on_stdin=args.stop_on_stdin,
                                          sandbox=args.sandbox, resource_client=args.resource_client))
            finally:
                diagnostics.close()
            return
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except VehicleCatalogError as error:
        report_catalog_error(error)
        parser.exit(1, f'Error: {cli_text(error)}\n')
    except (OSError, ValueError) as error:
        parser.exit(1, f'Error: {cli_text(error)}\n')
    except KeyboardInterrupt:
        return
