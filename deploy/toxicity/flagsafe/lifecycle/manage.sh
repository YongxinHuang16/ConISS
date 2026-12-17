#!/usr/bin/env bash
set -Eeuo pipefail
TASK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND="${FRONTEND_CONTAINER:-toxicity-frontend}"
CONTROLLER="toxicity-lifecycle"
JOB_CONFIG_PATH="${JOB_CONFIG_PATH:-/root/debug_hyx/toxicity-jrun-b/toxicity-backend-b.plain.yaml}"
STATE="$TASK_DIR/state"
IMAGE="toxicity-lifecycle:v1.0.3"

snapshot() {
  docker exec "$FRONTEND" wget -q -O- -T 25 "http://127.0.0.1:8091/_lifecycle/status${1:-}"
}

case "${1:-status}" in
  build)
    BASE_IMAGE="$(docker inspect jrun-server --format '{{.Config.Image}}')"
    docker image inspect "$BASE_IMAGE" >/dev/null
    docker build --pull=false --build-arg "BASE_IMAGE=$BASE_IMAGE" -t "$IMAGE" "$TASK_DIR"
    ;;
  start)
    test -s "$JOB_CONFIG_PATH"
    docker inspect "$FRONTEND" --format '{{.State.Running}}' | grep -qx true
    if docker inspect "$CONTROLLER" >/dev/null 2>&1; then
      echo "Controller already exists. Use status; do not create a second controller." >&2
      exit 1
    fi
    mkdir -p "$STATE"
    chmod 700 "$STATE"
    if [[ -e "$STATE/auto-stop.enabled" ]]; then
      echo "Run ./manage.sh disable before creating a controller, then enable after routing checks." >&2
      exit 1
    fi
    docker run -d --name "$CONTROLLER" --restart unless-stopped \
      --network "container:$FRONTEND" \
      --read-only --cap-drop ALL --security-opt no-new-privileges \
      -e JRUN_BASE_URL="${JRUN_BASE_URL:-http://172.17.0.1:8090}" \
      -e BACKEND_BASE_URL=http://127.0.0.1:7863 \
      -e JOB_NAME=flagsafe-toxicity-backend \
      -e IDLE_SECONDS=21600 \
      -v "$JOB_CONFIG_PATH:/etc/toxicity/job.yaml:ro" \
      -v "$STATE:/state" \
      "$IMAGE"
    ;;
  route-on)
    snapshot
    docker cp "$FRONTEND:/etc/nginx/conf.d/default.conf" "$TASK_DIR/nginx.live.conf"
    if [[ ! -e "$TASK_DIR/nginx.before-lifecycle.conf" ]]; then
      cp -p "$TASK_DIR/nginx.live.conf" "$TASK_DIR/nginx.before-lifecycle.conf"
    fi
    python3 "$TASK_DIR/patch_nginx.py" "$TASK_DIR/nginx.live.conf" "$TASK_DIR/nginx.lifecycle.conf"
    docker cp "$TASK_DIR/nginx.lifecycle.conf" "$FRONTEND:/etc/nginx/conf.d/default.conf"
    if ! docker exec "$FRONTEND" nginx -t; then
      docker cp "$TASK_DIR/nginx.live.conf" "$FRONTEND:/etc/nginx/conf.d/default.conf"
      echo "Validation failed; restored the previous file. No reload performed." >&2
      exit 1
    fi
    docker exec "$FRONTEND" nginx -s reload
    ;;
  async-assets)
    CURRENT="$(snapshot)"
    python3 -c 'import json,sys; assert json.loads(sys.argv[1]).get("version") in {"1.0.1", "1.0.2", "1.0.3"}, "Start lifecycle v1.0.1 or later before patching frontend assets"' "$CURRENT"
    docker cp "$FRONTEND:/usr/share/nginx/html/app.js" "$TASK_DIR/app.live.js"
    docker cp "$FRONTEND:/usr/share/nginx/html/index.html" "$TASK_DIR/index.live.html"
    if [[ ! -e "$TASK_DIR/app.before-async.js" ]]; then
      cp -p "$TASK_DIR/app.live.js" "$TASK_DIR/app.before-async.js"
      cp -p "$TASK_DIR/index.live.html" "$TASK_DIR/index.before-async.html"
    fi
    python3 "$TASK_DIR/patch_frontend.py" \
      "$TASK_DIR/app.live.js" "$TASK_DIR/app.async.js" \
      "$TASK_DIR/index.live.html" "$TASK_DIR/index.async.html"
    docker cp "$TASK_DIR/app.async.js" "$FRONTEND:/usr/share/nginx/html/app.js"
    docker cp "$TASK_DIR/index.async.html" "$FRONTEND:/usr/share/nginx/html/index.html"
    echo "Frontend uses asynchronous analysis and short polling. Reload the browser page."
    ;;
  sync-assets)
    test -s "$TASK_DIR/app.before-async.js"
    test -s "$TASK_DIR/index.before-async.html"
    docker cp "$TASK_DIR/app.before-async.js" "$FRONTEND:/usr/share/nginx/html/app.js"
    docker cp "$TASK_DIR/index.before-async.html" "$FRONTEND:/usr/share/nginx/html/index.html"
    echo "Restored frontend assets from before the asynchronous patch."
    ;;
  timeout)
    VALUE="${2:?Usage: ./manage.sh timeout SECONDS}"
    [[ "$VALUE" =~ ^[0-9]+$ ]] && (( VALUE >= 60 && VALUE <= 604800 ))
    mkdir -p "$STATE"
    printf '%s\n' "$VALUE" > "$STATE/idle-seconds.next"
    mv "$STATE/idle-seconds.next" "$STATE/idle-seconds"
    echo "Idle timeout updated to $VALUE seconds; no restart required."
    ;;
  enable)
    docker exec "$FRONTEND" grep -Eq 'proxy_pass[[:space:]]+http://127\.0\.0\.1:8091([/;[:space:]])' /etc/nginx/conf.d/default.conf
    snapshot
    python3 -c 'import json,time,sys; from pathlib import Path; p=Path(sys.argv[1]); p.write_text(json.dumps({"enabled_at":time.time()})); p.chmod(0o600)' "$STATE/auto-stop.next"
    mv "$STATE/auto-stop.next" "$STATE/auto-stop.enabled"
    echo "Automatic shutdown enabled; a fresh idle interval starts now."
    ;;
  disable)
    if [[ -e "$STATE/auto-stop.enabled" ]]; then
      mv "$STATE/auto-stop.enabled" "$STATE/auto-stop.disabled"
    fi
    echo "Automatic shutdown disabled. The GPU job has not been stopped."
    ;;
  route-off)
    "$0" disable
    test -s "$TASK_DIR/nginx.before-lifecycle.conf"
    docker cp "$TASK_DIR/nginx.before-lifecycle.conf" "$FRONTEND:/etc/nginx/conf.d/default.conf"
    docker exec "$FRONTEND" nginx -t
    docker exec "$FRONTEND" nginx -s reload
    echo "Restored direct FRP routing; controller kept alive to finish any existing requests."
    ;;
  status)
    docker ps -a --filter "name=^/$CONTROLLER$" --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}'
    QUERY=""
    if [[ "${2:-}" == "--refresh" ]]; then
      QUERY="?refresh=1"
    elif [[ -n "${2:-}" ]]; then
      echo "Usage: ./manage.sh status [--refresh]" >&2
      exit 2
    fi
    snapshot "$QUERY" | python3 -m json.tool
    ;;
  logs)
    docker logs --tail 80 "$CONTROLLER"
    ;;
  acknowledge-idle)
    [[ "${2:-}" == "--backend-confirmed-idle" ]] || {
      echo "First confirm there is no inference still running on Jiuding; then use --backend-confirmed-idle." >&2
      exit 1
    }
    docker exec "$FRONTEND" wget -q -O- -T 10 \
      --header='Content-Type: application/json' \
      --post-data='{"backend_confirmed_idle":true}' \
      http://127.0.0.1:8091/_lifecycle/acknowledge-idle
    ;;
  *)
    echo "Usage: $0 {build|start|route-on|async-assets|sync-assets|timeout SECONDS|enable|disable|status|logs|route-off|acknowledge-idle --backend-confirmed-idle}" >&2
    exit 2
    ;;
esac
