# Sourced by the Unix launchers before creating the project's virtual environment.
solbreaker_python() {
    local candidate machine
    if [[ -n ${SOLBREAKER_PYTHON:-} ]]; then
        set -- "$SOLBREAKER_PYTHON"
    elif [[ $(uname -s) == Darwin ]]; then
        # Finder's PATH may omit the Homebrew prefix and Apple's python3 can be 3.9.
        set -- python3.12 /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 \
            python3 /opt/homebrew/bin/python3 /usr/local/bin/python3 \
            python3.13 python3.14 python3.11
    else
        set -- python3
    fi
    machine=''
    if [[ $(uname -s) == Darwin ]]; then machine=$(uname -m); fi
    for candidate in "$@"; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c '
import platform, sys
machine = sys.argv[1]
supported = sys.version_info >= (3, 11) and platform.python_implementation() == "CPython"
if machine:
    supported = supported and platform.machine() == machine and sys.version_info < (3, 15)
sys.exit(0 if supported else 1)
' "$machine"; then
            command -v "$candidate"
            return
        fi
    done
    echo 'Install CPython (macOS: native 3.11–3.14) or set SOLBREAKER_PYTHON to its executable path.' >&2
    return 1
}
