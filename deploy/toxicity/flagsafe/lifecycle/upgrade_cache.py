"""Prepare a separate runtime for an existing v1.1.2 three-Job installation.

Uses only the host Python standard library. Does not change running containers,
submit jobs, or print YAML, environment variables or request payloads.
"""
import argparse
import json
from pathlib import Path
import re

from prepare import DEST, LIFE, TERMINAL, capture, package, write_jobs


SOURCE = Path("/root/debug_hyx/three-job-runtime-v1.1.2/jobs")
MODELS = ("gpt2-small", "llama2-7b-chat", "mistral-7b-base")
OLD = "/share/project/shared/models/flagsafe/toxity/deploy/three-jobs-v1.1.2/"
NEW = "/share/project/shared/models/flagsafe/toxity/deploy/three-jobs-v1.1.3/"


def convert(source, dest):
    plan = json.loads((source / "plan.json").read_text())
    old = plan["overlay_sha256"]
    new = package()["hashes"]
    if (set(plan["routes"]) != set(MODELS) or set(old) != set(new)
            or not re.fullmatch("[a-f0-9]{64}", old["server.py"])
            or old["llama_prefill.py"] != new["llama_prefill.py"]):
        raise SystemExit("原部署的模型或 Llama 模板与预期不一致，未创建配置。")
    docs = {}
    for key in MODELS:
        # Preserve every byte of the existing resource, FRP and run settings.
        raw = (source / (key + ".yaml")).read_bytes()
        for before, after in [(OLD + name, NEW + name) for name in sorted(new)] + [
                (old["server.py"], new["server.py"])]:
            if raw.count(before.encode()) != 1:
                raise SystemExit(key + " 未使用预期的 v1.1.2 启动文件和校验值。")
            raw = raw.replace(before.encode(), after.encode())
        docs[key] = raw.decode()
    plan["overlay_sha256"] = new
    write_jobs(dest, plan, docs)


def require_inactive(snapshot, version):
    if (snapshot["mode"] != "per_model" or snapshot["version"] != version
            or set(snapshot["models"]) != set(MODELS)):
        raise SystemExit("控制器版本或模型列表与本次切换不匹配。")
    for key, state in snapshot["models"].items():
        empty = not state["job_status"] and not state["owned_job_id"] and not state["job_id"]
        if (state["model_key"] != key or state["phase"] != "off"
                or state["active_requests"] != 0 or state["job_status_error"]
                or any(state[flag] is not False for flag in (
                    "job_status_stale", "shutdown_inhibited", "submit_outcome_uncertain", "waiting_for_stop"))
                or not (state["job_status"] in TERMINAL or empty)):
            raise SystemExit(key + " 尚未确认空闲并停止，请先核对九鼎和控制器状态。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "check", "check-rollback"])
    opts = parser.parse_args()
    rollback = opts.action == "check-rollback"
    mounted = capture("docker", "inspect", LIFE, "--format",
                      '{{range .Mounts}}{{if eq .Destination "/etc/toxicity/jobs"}}{{.Source}}{{end}}{{end}}')
    if mounted.strip() != str(DEST / "jobs" if rollback else SOURCE):
        raise SystemExit("运行中控制器的挂载路径与预期不一致。")
    if opts.action == "prepare":
        convert(SOURCE, DEST)
        print("已生成候选配置", DEST / "jobs", "，请执行 bash lifecycle/manage.sh verify-multi")
        return
    snapshot = json.loads(capture("docker", "exec", LIFE, "python", "-B", "-c",
                          "import urllib.request; print(urllib.request.urlopen("
                          "'http://127.0.0.1:8091/_lifecycle/status?refresh=1', timeout=60).read().decode())",
                          timeout=65))
    require_inactive(snapshot, "1.1.3" if rollback else "1.1.2")
    print("三个 Job 均已停止，当前无活动请求。本次仅检查状态。")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise SystemExit("读取部署或状态失败，请核对配置。错误类型 " + type(exc).__name__) from None
