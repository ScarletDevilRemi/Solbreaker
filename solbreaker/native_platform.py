"""Platform and artifact conventions shared by source setup and runtime loaders."""
import platform
import sys

SERVER_CRATES = ('sim_core', 'impact_core', 'armor_query', 'physics_core')


def supported_host():
    machine = platform.machine().lower()
    if sys.platform == 'darwin':
        return machine in ('x86_64', 'arm64')
    return sys.platform in ('linux', 'win32') and machine in ('x86_64', 'amd64')


def library_filename(crate, *, cargo_output=False):
    name = 'solbreaker_physics_core' if crate == 'physics_core' else 'tfs_' + crate
    if sys.platform == 'win32':
        return name + '.dll'
    prefix = 'lib' if cargo_output or crate in ('physics_core', 'rapier_dynamic') else ''
    extension = '.dylib' if sys.platform == 'darwin' else '.so'
    return prefix + name + extension
