#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
config=$(docker inspect toxicity-lifecycle --format '{{range .Mounts}}{{if eq .Destination "/etc/toxicity/job.yaml"}}{{.Source}}{{end}}{{end}}')
[[ -f "$config" ]]
exec 9>"$config.deploy.lock"
flock -n 9
action=${1:-}
work=$(mktemp -d "$(dirname "$config")/.dual-gpu.XXXXXXXX")
trap 'rm -f -- "$work/next" "$work/status"; rmdir "$work"' EXIT
case "$action" in
plan|apply)
  image=${2:-}
  if [[ -z "$image" ]]; then
    image=$(docker exec toxicity-lifecycle python -c '
import yaml
with open("/etc/toxicity/job.yaml") as f:
    current = yaml.safe_load(f)["job"]["image"]
print(current.rsplit(":", 1)[0] + ":v1.0.4")
')
  fi
  docker exec -i toxicity-lifecycle python -c "$(cat "$here/job_config.py")" "$image" < "$config" > "$work/next"
  ;;
rollback)
  backup_file=${2:?请传入切换时打印的备份路径}
  [[ "$backup_file" == "$config".before-dual.* && -f "$backup_file" ]]
  cp -- "$backup_file" "$work/next"
  ;;
*) echo '用法: bash rollout.sh plan|apply [完整镜像地址] 或 bash rollout.sh rollback <备份文件>'; exit 2 ;;
esac
docker exec -i toxicity-lifecycle python -c '
import sys,yaml
job=yaml.safe_load(sys.stdin)["job"]
r=job["resource_config"]
print("镜像",job["image"])
for model, count in zip(r["accelerator_model"],r["accelerator_count"]): print(model,count)
' < "$work/next"
if [[ "$action" == plan ]]; then
  curl --noproxy '*' --silent --show-error --max-time 330 \
    -F "file=@$work/next;filename=toxicity-dual.yaml;type=application/x-yaml" \
    'http://127.0.0.1:8090/submit?dry_run=true' > "$work/status"
  python3 - "$work/status" <<'PY'
import json,sys
from pathlib import Path
data=json.loads(Path(sys.argv[1]).read_text())
print("jrun dry_run exit_code =",data.get("exit_code"))
for line in str(data.get("stdout","")).splitlines():
    if line.strip().startswith(("Auto placement:", "Queue:", "(dry run")): print(line.strip())
if data.get("exit_code")!=0: sys.exit("预览未成功，请查 jrun 的队列/资源匹配信息。")
PY
  exit 0
fi
docker exec toxicity-frontend wget -qO- -T 30 'http://127.0.0.1:8091/_lifecycle/status?refresh=1' | python3 -c '
import json,sys
s=json.load(sys.stdin)
print("当前状态", s["phase"], s["job_status"], "活动请求", s["active_requests"])
if s["job_name"]!="flagsafe-toxicity-backend" or s["phase"]!="off" or s["active_requests"]!=0 or any(s[k] for k in ("job_status_stale","job_status_error","shutdown_inhibited","waiting_for_stop","submit_outcome_uncertain")):
    sys.exit("请等旧 Job 停止、所有请求结束后再切换。")
'
if cmp -s "$work/next" "$config"; then echo '当前配置与目标一致。'; exit 0; fi
backup=$(mktemp "${config}.before-dual.XXXXXXXX")
cp -p -- "$config" "$backup"
printf '回退命令：bash %q rollback %q\n' "$here/rollout.sh" "$backup"
expected=$(sha256sum "$work/next" | cut -d' ' -f1)
since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
# Preserve the inode of the file bind-mounted into the controller.
if cat "$work/next" > "$config" && docker restart toxicity-lifecycle >/dev/null; then
  for ((i=0;i<30;i++)); do
    if docker logs --since "$since" toxicity-lifecycle 2>&1 | grep -F "config_sha256=$expected" >/dev/null &&
       docker exec toxicity-frontend wget -qO /dev/null -T 3 http://127.0.0.1:8091/healthz; then
      echo '控制器已读取目标配置。'; exit 0
    fi
    sleep 1
  done
fi
cat "$backup" > "$config"
docker restart toxicity-lifecycle >/dev/null
echo '目标配置启动未确认，已还原之前的 YAML 并重启控制器。' >&2
exit 1
