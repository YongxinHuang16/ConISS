"""Local-only checks for the existing Kingsoft deployment. No container restarts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile

BUNDLE = None  # filled by --emit when streaming only check or dry-run over SSH
DEST = Path("/root/debug_hyx/three-job-runtime-v1.1.3")
FRONT = "toxicity-frontend"
LIFE = "toxicity-lifecycle"
API = "http://127.0.0.1:8090"
TERMINAL = {"Stopped", "Failed", "Cancelled", "Canceled", "Succeed", "Rejected", "Completed", "Succeeded"}


def package():
    root = Path(__file__).resolve().parents[1]
    return dict(fleet=(root / "lifecycle/fleet.py").read_text(),
                plan=(root / "frontend/jrun/plan.yaml").read_text(),
                hashes={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in (root / "backend/server.py",
                                     root / "backend/reward_model_two_dev/llama_prefill.py")})


def capture(*args, data=None, timeout=30):
    """Do not print config, environment, or raw upstream errors."""
    proc = subprocess.run(args, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout, check=False)
    if proc.returncode:
        raise SystemExit("检查未通过，命令 " + " ".join(args[:3]) + "，退出码 " + str(proc.returncode))
    return proc.stdout.decode()


def write_jobs(dest, plan, docs):
    if dest.exists():
        raise SystemExit("候选目录已经存在，未覆盖；请核对版本及此前的配置。")
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        runtime = Path(temp) / "runtime"
        runtime.mkdir(mode=0o700)
        jobs = runtime / "jobs"
        jobs.mkdir(mode=0o700)
        for name, text in [("plan.json", json.dumps(plan, indent=2))] + [
                (key + ".yaml", data) for key, data in docs.items()]:
            path = jobs / name
            path.write_text(text, encoding="utf-8")
            path.chmod(0o600)
        runtime.rename(dest)


def placement_choices(plan):
    return list(zip(plan["queue_category"], plan["accelerator_model"], plan["accelerator_count"]))


# Read only the resource policy, never the mounted job, in jrun-server.
# Resolve the same import path as /app/jrun_http_cli.py without invoking submit.
JRUN_PROBE = """
import json, sys
sys.path[0] = "/app"
from jrun.models import Job, ResourceConfig, job_target, validate_job, queue_category_alias
rc = ResourceConfig.from_dict(json.loads(sys.argv[1]))
target = job_target(Job(name="toxicity-check", resource_config=rc), None)
if not hasattr(target, "placement_choices"):
    print("[]")
else:
    validate_job(Job(name="toxicity-check", resource_config=rc), None)
    print(json.dumps([(queue_category_alias(c), m, n) for c, m, n in target.placement_choices(rc)]))
"""


def check_placement(plan):
    resource = {k: plan[k] for k in ("queue_category", "accelerator_model", "accelerator_count")}
    resource["queue_name"] = "auto"
    actual = json.loads(capture("docker", "exec", "jrun-server", "python", "-B", "-c",
                                JRUN_PROBE, json.dumps(resource)))
    if actual != [list(row) for row in placement_choices(plan)]:
        raise SystemExit("容器内 jrun 模块无法按预期配对队列、卡型和卡数。未发起试算，请核对 CLI。")
    print("jrun 已确认候选顺序", " → ".join(f"{c} {m} × {n}" for c, m, n in actual), flush=True)


def preview_result(response, route, plan):
    data = json.loads(response)
    stdout = data.get("stdout", "")
    if (data.get("exit_code") != 0 or "(dry run, nothing submitted)" not in stdout
            or "Auto placement:" not in stdout or "Job: " + route["job_name"] not in stdout):
        raise SystemExit("未得到明确的 dry run 调度结果，请核对 v0.3.0 服务及配置。")
    match = re.search(r"^\s*" + re.escape(route["job_name"]) +
                      r": (dedicated|idle) [^\n]+? ([A-Za-z0-9_.-]+) x(\d+) - (.+)$", stdout, re.M)
    if not match or (match[1], match[2], int(match[3])) not in placement_choices(plan):
        raise SystemExit("试算结果与允许的队列、卡型和卡数组合不匹配，停止。")
    if match[4].startswith("free cards, starts now"):
        status = "预计可启动"
    elif match[4].startswith("queued on the platform"):
        status = "预计排队"
    else:
        raise SystemExit("没有提交名额或调度结果未知，请勿切换。")
    return f"{match[1]} / {match[2]} × 1 / {status}"


def dry_run(result):
    schema = json.loads(capture("curl", "--noproxy", "*", "-fsS", "--max-time", "10", API + "/openapi.json"))
    params = schema["paths"]["/submit"]["post"].get("parameters", [])
    if not any(p.get("name") == "dry_run" and p.get("in") == "query" for p in params):
        raise SystemExit("当前服务未声明 dry_run 参数，已停止，不会请求 /submit。")
    plan = result["plan"]
    for key, route in plan["routes"].items():
        doc = result["docs"][key]
        if "DRY_RUN_ONLY" not in doc:
            raise SystemExit("只允许使用脱敏的试算配置。")
        raw = capture("curl", "--noproxy", "*", "-fsS", "--connect-timeout", "10", "--max-time", "330",
                      "-F", "file=@-;filename=" + key + ".yaml;type=application/x-yaml",
                      API + "/submit?dry_run=true", data=doc.encode(), timeout=345)
        print(key, preview_result(raw, route, plan), flush=True)


def inspect_names(plan):
    """One explicit status snapshot. Do not submit or stop any job."""
    safe = True
    for route in plan["routes"].values():
        name = route["job_name"]
        payload = capture("curl", "--noproxy", "*", "-sS", "--max-time", "25",
                          "--get", "--data-urlencode", "name_or_id=" + name, API + "/status")
        result = json.loads(payload)
        stdout = str(result.get("stdout", "")).strip()
        error = str(result.get("stderr") or result.get("error") or "").strip()
        no_match = r"(?:Error: )?no job or search matching ['\"]" + re.escape(name) + r"['\"]\.?"
        if ((result.get("exit_code") == 0 and re.fullmatch(no_match, stdout, re.I))
                or (result.get("exit_code") == 1 and not stdout and re.fullmatch(no_match, error, re.I))):
            print(name, "暂未跟踪同名作业")
            continue
        clean = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", stdout)
        matches = re.findall(r"^\s*" + re.escape(name) + r"\s+([A-Za-z]+)\b", clean, re.M)
        if result.get("exit_code") == 0 and len(matches) == 1 and matches[0].capitalize() in TERMINAL:
            print(name, "上次作业已结束")
            continue
        print(name, "可能存在活动作业或查询异常，请在九鼎核对")
        safe = False
    return safe


def check_ports(plan):
    # Reading a direct health endpoint cannot wake a GPU job.
    probe = """
import http.client, sys, json
replies = {}
for port in sys.argv[1:]:
    conn = http.client.HTTPConnection('127.0.0.1', int(port), timeout=4)
    try:
        conn.request('GET', '/api/health')
        replies[port] = 'http ' + str(conn.getresponse().status)
    except (ConnectionResetError, http.client.RemoteDisconnected, BrokenPipeError):
        replies[port] = 'closed'
    except (OSError, http.client.HTTPException):
        replies[port] = 'unknown'
    finally:
        conn.close()
print(json.dumps(replies))
"""
    ports = [str(route["port"]) for route in plan["routes"].values()]
    result = json.loads(capture("docker", "exec", LIFE, "python", "-B", "-c", probe, *ports))
    safe = True
    for port in ports:
        status = result[port]
        if status == "closed":
            print(port, "未收到后端 HTTP 响应，连接已关闭")
        elif status == "unknown":
            print(port, "探测超时或状态未知，请在九鼎确认 provider 已退出")
            safe = False
        else:
            print(port, "仍有后端响应，请先确认其归属")
            safe = False
    return safe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "dry-run", "prepare"], default="check", nargs="?")
    parser.add_argument("--emit", action="store_true", help="create an in-memory SSH preflight script")
    parser.add_argument("--image", help="Optional published Jiuding v1.1.3 image, otherwise reuse the live image")
    args = parser.parse_args()
    if args.emit and not BUNDLE:
        print(Path(__file__).read_text().replace("BUNDLE = None  #", "BUNDLE = " + repr(package()) + "  #", 1))
        return
    if BUNDLE and args.mode == "prepare":
        raise SystemExit("预检脚本不写入配置。请在独立的完整部署目录中准备配置。")
    if socket.gethostname().split(".")[0] != "vm10-0-10-93":
        raise SystemExit("请在 baai-flagsafe 上运行。")
    os.umask(0o077)
    bundle = BUNDLE or package()
    front_id = capture("docker", "inspect", FRONT, "--format", "{{.Id}}").strip()
    network = capture("docker", "inspect", LIFE, "--format", "{{.HostConfig.NetworkMode}}").strip()
    if network not in ("container:" + front_id, "container:" + FRONT):
        raise SystemExit("Lifecycle 未与当前前端共享网络，请先确认容器。")
    state = json.loads(capture("docker", "exec", FRONT, "wget", "-qO-", "-T", "25",
                               "http://127.0.0.1:8091/_lifecycle/status?refresh=1"))
    if state.get("job_name") != "flagsafe-toxicity-backend":
        raise SystemExit("当前控制器不处于预期的单 Job 模式，未继续。")
    safe = (state["phase"] == "off" and state["active_requests"] == 0
            and state["job_status"] in TERMINAL
            and not any(state[k] for k in ("shutdown_inhibited", "waiting_for_stop", "submit_outcome_uncertain",
                                           "job_status_error", "job_status_stale")))
    print("旧控制器", state["version"], state["phase"], state["job_status"], "活动请求", state["active_requests"],
          "自动关停", state["auto_stop_enabled"], "空闲秒数上限", state["idle_limit_seconds"], flush=True)
    if not safe:
        print("旧 Job 尚未确认终止，或存在活动请求、状态异常。此时不可切换。", flush=True)
    health = json.loads(capture("curl", "--noproxy", "*", "-fsS", "--max-time", "10", API + "/health"))
    if health.get("status") != "ok":
        raise SystemExit("jrun HTTP 服务健康检查失败。")
    version = capture("docker", "exec", "jrun-server", "python", "-B", "-c",
                      'import sys; sys.path[0]="/app"; import jrun; print(getattr(jrun, "__version__", ""))').strip()
    print("jrun HTTP 健康检查通过，容器内 Python 模块版本",
          version if re.fullmatch(r"[0-9.]+", version) else "未知", flush=True)
    if version != "0.3.0":
        print("当前模块和候选包测试版本不同，请确认 jrun-server 的实际 CLI 版本。", flush=True)
    nginx = capture("docker", "exec", FRONT, "cat", "/etc/nginx/conf.d/default.conf")
    if (not re.search(r"(?m)^\s*proxy_pass\s+http://127\.0\.0\.1:8091[/;\s]", nginx)
            or re.search(r"(?m)^\s*proxy_pass\s+http://127\.0\.0\.1:786[345][/;\s]", nginx)):
        raise SystemExit("请检查 Nginx 是否将推理请求统一转发至 Lifecycle 8091。")
    visitor = capture("docker", "exec", FRONT, "cat", "/etc/frp/frpc-visitor.toml")
    names = set(re.findall(r"\{\{\s*\.Envs\.([A-Za-z_][A-Za-z_0-9]*)\s*\}\}", visitor))
    env = {name: capture("docker", "exec", FRONT, "printenv", name).rstrip("\n") for name in names}
    net = capture("docker", "exec", FRONT, "cat", "/proc/net/tcp")
    ports = {int(f[1].split(":")[1], 16) for line in net.splitlines()
             if (f := line.split()) and len(f) > 3 and f[3] == "0A" and f[1].startswith("0100007F:")}
    payload = json.dumps(dict(visitor=visitor, env=env, mode=args.mode, plan=bundle["plan"],
                              hashes=bundle["hashes"], image=args.image)).encode()
    # The current controller already ships PyYAML. Only non-secret source is passed in argv.
    proc = subprocess.run(["docker", "exec", "-i", LIFE, "python", "-B", "-c", bundle["fleet"]],
                          input=payload, capture_output=True, timeout=30)
    if proc.returncode:
        last = proc.stderr.decode(errors="replace").strip().splitlines()
        msg = last[-1] if last and re.fullmatch(r"[a-zA-Z0-9 .,;:_/-]{1,145}", last[-1]) else "unknown format"
        raise SystemExit("配置校验未通过，未修改任何容器。 " + msg)
    result = json.loads(proc.stdout)
    check_placement(result["plan"])
    print("候选后端基础镜像", result["image"])
    for key, route in result["plan"]["routes"].items():
        if route["port"] not in ports:
            raise SystemExit(f"{key} 本地端口未在 127.0.0.1 监听")
        print(key, route["port"], route["channel"], "监听及配置匹配")
    print("本地 visitor 已监听，尚需实测新 Job 注册及推理。", flush=True)
    if args.mode in ("check", "prepare"):
        names_clear = inspect_names(result["plan"])
        ports_clear = check_ports(result["plan"])
        safe = safe and names_clear and ports_clear
        print("切换前状态", "可进入下一步核对" if safe else "暂不切换", flush=True)
    if args.mode == "dry-run":
        dry_run(result)
        print("三个模型试算完成，未提交实际 GPU Job。")
    elif args.mode == "prepare":
        if not safe:
            raise SystemExit("作业或通道尚未确认空闲，未写入正式配置。")
        write_jobs(DEST, result["plan"], result["docs"])
        print("已生成独立配置", str(DEST / "jobs"), "未切换。")
    else:
        print("预检完成，未向 /submit 发送请求。")
        if not safe:
            raise SystemExit("暂不切换。请核对上面的作业和通道状态。")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit("预检失败，未输出配置内容。错误类型 " + type(exc).__name__)
