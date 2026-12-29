#!/usr/bin/env bash
# Never send production FRP credentials to the dry-run endpoint.
set -euo pipefail
exec python3 -B "$(dirname "$0")/prepare.py" dry-run "$@"
