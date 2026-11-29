"""Build the native kernels serially from their locked Rust sources."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solbreaker.native_platform import library_filename, supported_host


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--physics-core', action='store_true',
                        help='Compatibility option; the native ground controller is always built')
    parser.add_argument('--with-legacy-fixture', action='store_true',
                        help='Build the offline Rapier fixture library required by Linux updaters through 0.3.0')
    args = parser.parse_args()
    if not supported_host() or not 1 <= args.jobs <= 8:
        parser.error('Use macOS (Apple Silicon/Intel) or Linux/Windows x86-64 and 1..8 build jobs')
    root = Path(__file__).resolve().parents[1]/'solbreaker/native'
    crates = ['sim_core', 'impact_core', 'armor_query', 'physics_core']
    if args.with_legacy_fixture:
        crates.append('rapier_dynamic')
    for directory in crates:
        crate = root/directory
        subprocess.run(['cargo', 'build', '--locked', '--release', '--jobs', str(args.jobs),
                        '--manifest-path', str(crate/'Cargo.toml')], check=True)
        target = Path(os.environ.get('CARGO_TARGET_DIR', crate/'target')).resolve()
        built = target/'release'/library_filename(directory, cargo_output=True)
        destination = crate/library_filename(directory)
        descriptor, temporary = tempfile.mkstemp(prefix='.native-', dir=crate)
        os.close(descriptor)
        try:
            shutil.copyfile(built, temporary)
            os.chmod(temporary, 0o755)
            os.replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)
        print(destination, flush=True)
    subprocess.run([sys.executable, Path(__file__).with_name('build_contact_queries.py'),
                    '--optional'], check=True)


if __name__ == '__main__':
    main()
