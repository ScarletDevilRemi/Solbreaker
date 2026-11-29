"""Build the Finder application for this checkout and its native Python environment."""
import hashlib
import os
from pathlib import Path
import platform
import plistlib
import shlex
import subprocess
import sys
import sysconfig
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT/'runtime/Solbreaker.app'
SOURCE = ROOT/'tools/macos_launcher.m'


def build():
    if sys.platform != 'darwin' or Path(sys.prefix).resolve() != (ROOT/'.venv').resolve():
        raise ValueError('Build the macOS app with the project .venv/bin/python')
    import fcntl
    APP.parent.mkdir(exist_ok=True)
    with (APP.parent/'macos-app-build.lock').open('ab') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build_locked()


def build_locked():
    version = tomllib.loads((ROOT/'pyproject.toml').read_text())['project']['version']
    info = plistlib.dumps(dict(
        CFBundleName='Solbreaker', CFBundleDisplayName='Solbreaker', CFBundleExecutable='Solbreaker',
        CFBundleIdentifier='org.solbreaker.launcher', CFBundlePackageType='APPL',
        CFBundleVersion=version, CFBundleShortVersionString=version, CFBundleIconFile='Solbreaker.icns',
        SolbreakerProject=str(ROOT), NSHighResolutionCapable=True,
    ))
    icon = ROOT/'solbreaker/assets/solbreaker.png'
    contents = APP/'Contents'
    executable = contents/'MacOS/Solbreaker'
    receipt = ROOT/'runtime/macos-app-build.sha256'
    architecture = platform.machine()
    digest = hashlib.sha256(info + SOURCE.read_bytes() + Path(__file__).read_bytes()
                            + icon.read_bytes() + sys.version.encode() + sys.base_prefix.encode()
                            + architecture.encode()).hexdigest()
    if (executable.is_file() and (contents/'Info.plist').is_file() and
            (contents/'Resources/Solbreaker.icns').is_file() and receipt.is_file() and receipt.read_text() == digest):
        return
    executable.parent.mkdir(parents=True, exist_ok=True)
    resources = contents/'Resources'
    resources.mkdir(exist_ok=True)
    config = Path(sys.base_prefix)/'bin'/f'python{sys.version_info.major}.{sys.version_info.minor}-config'
    flags = shlex.split(subprocess.check_output([config, '--embed', '--ldflags'], text=True))
    # Relocatable shared CPython distributions can emit -lpython without its -L path.
    libdir = sysconfig.get_config_var('LIBDIR')
    with tempfile.TemporaryDirectory(dir=ROOT/'runtime') as temporary:
        work = Path(temporary)
        subprocess.run(['xcrun', 'clang', '-arch', architecture, '-O2', '-fobjc-arc',
                        '-framework', 'Foundation', '-L'+libdir, '-Xlinker', '-rpath', '-Xlinker', libdir,
                        '-I'+sysconfig.get_path('include'), str(SOURCE), *flags,
                        '-o', str(work/'Solbreaker')], check=True)
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QImage
        app_icon = QImage(str(icon)).scaled(1024, 1024, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        if not app_icon.save(str(work/'Solbreaker.icns'), 'icns'):
            raise ValueError('Could not generate the Finder icon')
        (work/'Info.plist').write_bytes(info)
        os.replace(work/'Solbreaker.icns', resources/'Solbreaker.icns')
        os.replace(work/'Info.plist', contents/'Info.plist')
        os.replace(work/'Solbreaker', executable)
        subprocess.run(['codesign', '--force', '--sign', '-', str(APP)], check=True)
        (work/'receipt').write_text(digest)
        os.replace(work/'receipt', receipt)


if __name__ == '__main__':
    try:
        build()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f'Could not build Solbreaker.app: {error}')
