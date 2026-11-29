#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
# Finder starts Terminal with a limited PATH. Include the native build tools
# used by server preparation as well as the user's existing shell paths.
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin"
exec ./launch-gui.sh "$@"
