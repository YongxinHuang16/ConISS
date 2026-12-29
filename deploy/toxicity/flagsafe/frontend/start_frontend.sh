#!/bin/sh
set -eu

config="${FRPC_CONFIG:-/etc/frp/frpc-visitor.toml}"
log_file="${FRPC_LOG:-/var/log/frpc-visitor.log}"

if [ ! -x /usr/local/bin/frpc ]; then
    echo "[toxicity] frpc executable not found" >&2
    exit 1
fi

if [ ! -s "$config" ]; then
    echo "[toxicity] frpc config not found: $config" >&2
    exit 1
fi

echo "[toxicity] starting FRP visitor"
/usr/local/bin/frpc -c "$config" >"$log_file" 2>&1 &
frpc_pid=$!

echo "[toxicity] starting nginx on port 8083"
/docker-entrypoint.sh nginx -g "daemon off;" &
nginx_pid=$!

shutdown() {
    kill "$frpc_pid" "$nginx_pid" 2>/dev/null || true
    wait "$frpc_pid" "$nginx_pid" 2>/dev/null || true
}

trap "shutdown; exit 0" TERM INT

while kill -0 "$frpc_pid" 2>/dev/null && kill -0 "$nginx_pid" 2>/dev/null; do
    sleep 5
done

echo "[toxicity] nginx or frpc stopped unexpectedly" >&2
shutdown
exit 1
