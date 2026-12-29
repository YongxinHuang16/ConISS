#!/usr/bin/env bash
set -Eeuo pipefail

# jrun writes the provider config at startup. The operator supplies host data.
FRPC_CONFIG="${FRPC_CONFIG:-/tmp/toxicity-frpc-provider.toml}"
FRPC_BIN="${FRPC_BIN:-/usr/local/bin/frpc}"
FRP_SERVER_HOST="${FRP_SERVER_HOST:-${FRP_PROVIDER_ADDR:-}}"
FRP_SERVER_IP="${FRP_SERVER_IP:-}"

BACKEND_HEALTH_URL="${BACKEND_HEALTH_URL:-http://127.0.0.1:8000/api/health}"
BACKEND_START_TIMEOUT="${BACKEND_START_TIMEOUT:-60}"

if [[ ! -x "$FRPC_BIN" ]]; then
  echo "[flagsafe] frpc executable not found: $FRPC_BIN" >&2
  exit 1
fi

if [[ ! -s "$FRPC_CONFIG" ]]; then
  echo "[flagsafe] frpc provider config not found: $FRPC_CONFIG" >&2
  exit 1
fi

if [[ -n "$FRP_SERVER_IP" ]] && ! getent hosts "$FRP_SERVER_HOST" >/dev/null 2>&1; then
  [[ "$FRP_SERVER_HOST" =~ ^[A-Za-z0-9][A-Za-z0-9.-]*$ ]] || exit 1
  python -c 'import ipaddress,sys; ipaddress.ip_address(sys.argv[1])' "$FRP_SERVER_IP"
  echo "[flagsafe] adding FRP gateway host mapping: $FRP_SERVER_HOST" >&2
  printf '%s %s\n' "$FRP_SERVER_IP" "$FRP_SERVER_HOST" >> /etc/hosts
fi

cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM
  echo "[flagsafe] stopping backend and FRP provider" >&2
  [[ -n "${frpc_pid:-}" ]] && kill "$frpc_pid" 2>/dev/null || true
  [[ -n "${backend_pid:-}" ]] && kill "$backend_pid" 2>/dev/null || true
  [[ -n "${frpc_pid:-}" ]] && wait "$frpc_pid" 2>/dev/null || true
  [[ -n "${backend_pid:-}" ]] && wait "$backend_pid" 2>/dev/null || true
  exit "$exit_code"
}
trap cleanup EXIT INT TERM

echo "[flagsafe] starting backend core" >&2
/app/start_backend_core.sh "$@" &
backend_pid=$!

echo "[flagsafe] waiting for backend health endpoint" >&2
backend_ready=0
for ((second = 1; second <= BACKEND_START_TIMEOUT; second++)); do
  if ! kill -0 "$backend_pid" 2>/dev/null; then
    echo "[flagsafe] backend exited before becoming ready" >&2
    wait "$backend_pid"
  fi

  if python -c \
    'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=3)' "$BACKEND_HEALTH_URL" \
    >/dev/null 2>&1; then
    backend_ready=1
    break
  fi
  sleep 1
done

if [[ "$backend_ready" -ne 1 ]]; then
  echo "[flagsafe] backend health check timed out after ${BACKEND_START_TIMEOUT}s" >&2
  exit 1
fi

echo "[flagsafe] backend is ready; starting FRP provider" >&2
"$FRPC_BIN" -c "$FRPC_CONFIG" &
frpc_pid=$!

# A long-running service is healthy only while both the API and provider stay
# alive.  If either process exits, terminate the other and let Jiuding report
# the Job failure instead of leaving a partially working service running.
set +e
wait -n "$backend_pid" "$frpc_pid"
exit_code=$?
set -e

echo "[flagsafe] a required process exited with status $exit_code" >&2
exit "$exit_code"
