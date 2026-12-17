"""Add a runtime estimate to exported FlagSafe frontend assets."""
import re
import sys
import subprocess
import tempfile
from pathlib import Path

INITIAL = "后端就绪后的分析耗时将按所选模型和任务估算。GPU 排队和服务启动单独计时。"

HELPERS = r'''
let lastCompletedModel = null;

function beginRuntime(payload) {
  const run = {
    started: performance.now(),
    runningSince: null,
    mode: runtimeMode(payload.model_key)
  };
  lastCompletedModel = null;
  return run;
}

function runtimeKey(payload, mode) {
  return ["toxicity-runtime-v2", payload.model_key, payload.max_new_tokens,
    Number(payload.enable_localization), Number(payload.enable_repair), mode].join(":");
}

function recentDurations(key) {
  try {
    const values = JSON.parse(localStorage.getItem(key));
    return Array.isArray(values) ? values.filter(n => Number.isFinite(n) && n > 0).slice(-20) : [];
  } catch (_) { return []; }
}

function formatDuration(seconds) {
  const n = Math.max(1, Math.ceil(seconds));
  return n < 60 ? n + " 秒" : Math.floor(n / 60) + " 分" + (n % 60 ? n % 60 + " 秒" : "钟");
}

function runtimeMode(model) {
  if (!lastCompletedModel) return "unknown";
  return lastCompletedModel === model ? "repeat" : "switch";
}

// Planning ranges in seconds for a ready backend, before local calibration.
function defaultRange(payload, mode) {
  const small = payload.model_key === "gpt2-small";
  const repeat = mode === "repeat";
  let low = small ? 10 : repeat ? 20 : 60;
  let high = small ? 60 : repeat ? 120 : 300;
  const extraTokens = Math.max(0, payload.max_new_tokens - 10);
  low += extraTokens * (small ? 0.15 : 0.5);
  high += extraTokens * (small ? 0.5 : 2);
  if (payload.enable_localization) { low += small ? 10 : 30; high += small ? 60 : 180; }
  if (payload.enable_repair) { low += small ? 20 : 60; high += small ? 120 : 360; }
  return [low, high];
}

function calibratedRange(payload, mode) {
  const [low, high] = defaultRange(payload, mode);
  let samples = recentDurations(runtimeKey(payload, mode));
  const exact = samples.length > 0;
  if (!exact) {
    // Transfer only between execution modes of this exact model, token count and task.
    for (const other of ["unknown", "repeat", "switch", "startup"]) {
      if (other === mode) continue;
      const [otherLow, otherHigh] = defaultRange(payload, other);
      const scale = (low + high) / (otherLow + otherHigh);
      samples.push(...recentDurations(runtimeKey(payload, other)).map(n => n * scale));
    }
  }
  samples.sort((a, b) => a - b);
  if (!samples.length) return {low, high, source: "初始粗估"};
  // Two prior observations keep a single fast run from collapsing the range.
  const count = samples.length;
  const weight = exact ? count / (count + 2) : Math.min(0.35, count / (count + 5));
  const typical = samples[Math.floor((count - 1) / 2)];
  const slow = samples[Math.ceil(count * 0.9) - 1];
  return {
    low: (1 - weight) * low + weight * typical * 0.8,
    high: Math.max((1 - weight) * high + weight * slow * 1.25, exact ? slow : high),
    source: exact ? "已按 " + count + " 条同类记录校准" : "参考同配置其他运行记录粗估"
  };
}

function describeRange(range, elapsed = 0) {
  if (elapsed >= range.high) return "已超过预计范围，正在等待结果。";
  const upper = formatDuration(range.high - elapsed);
  const estimate = elapsed >= range.low ? "约 " + upper + " 以内" :
    "约 " + formatDuration(range.low - elapsed) + " 至 " + upper;
  return estimate + "（" + range.source + "）。";
}

function readyEstimate(payload, mode) {
  return "后端就绪后，加载模型和分析预计" + describeRange(calibratedRange(payload, mode));
}

function showRuntimeEstimate() {
  const payload = {
    model_key: $("#model-select").value, max_new_tokens: Number($("#token-select").value),
    enable_localization: $("#localization-option").checked, enable_repair: $("#repair-option").checked
  };
  $("#runtime-estimate").textContent = readyEstimate(payload, runtimeMode(payload.model_key)) +
    "如需冷启动，请另预留数分钟，GPU 排队时间取决于可用资源。";
}

function runningEstimate(run, payload, now) {
  if (run.runningSince === null) run.runningSince = now;
  const elapsed = (now - run.runningSince) / 1000;
  const range = calibratedRange(payload, run.mode);
  if (elapsed >= range.high) return "本次已超过预计范围，仍在等待结果。";
  return "预计还需" + describeRange(range, elapsed);
}

function recordRuntime(payload, run) {
  const now = performance.now();
  lastCompletedModel = payload.model_key;
  // Fast requests can finish before the first running poll. Their total is a conservative proxy.
  if (run.runningSince === null && run.mode !== "startup" && now - run.started < 5000) run.runningSince = run.started;
  if (run.runningSince !== null) {
    const key = runtimeKey(payload, run.mode);
    const seconds = (now - run.runningSince) / 1000;
    try { localStorage.setItem(key, JSON.stringify(recentDurations(key).concat(seconds).slice(-20))); }
    catch (_) { /* Storage is optional. */ }
  }
  showRuntimeEstimate();
  $("#runtime-estimate").textContent += " 上一次实际总耗时 " + formatDuration((now - run.started) / 1000) + "。";
}
'''.strip()


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"无法唯一定位 {old!r}，请核对前端版本。")
    return text.replace(old, new)


def patch(js, html):
    if "assets=runtime-estimate-3" in html and "function calibratedRange(" in js:
        return js, html
    if "assets=runtime-estimate-2" in html and "toxicity-runtime-v2" in js:
        a = js.index("let lastCompletedModel = null;")
        b = js.index("function init() {", a)
        js = js[:a] + HELPERS + "\n\n" + js[b:]
    else:
        js, html = install_estimate(js, html)
    js = once(js, "function init() {", 'function init() {\n  $("#analysis-form").addEventListener("change", showRuntimeEstimate);\n  showRuntimeEstimate();')
    if "async function toxicityRunWithPolling(" in js:
        js = once(js, '"后端离线时将自动申请 GPU，当前请求只提交一次。"',
                  'readyEstimate(payload, timing.mode) + " 若需申请 GPU，排队时间另计。"')
        js = once(js, "正在等待 GPU 或启动服务，暂时无法估算剩余时间。",
                  "正在等待 GPU 或启动服务，冷启动可能需要数分钟，排队时间取决于资源。")
    html = once(html, "assets=runtime-estimate-2", "assets=runtime-estimate-3")
    html, n = re.subn(r'(<p class="prompt-task-note" id="runtime-estimate">)[^<]*(</p>)',
                      lambda match: match[1] + INITIAL + match[2], html)
    if n != 1:
        raise ValueError("无法定位耗时提示。")
    return js, html


def install_estimate(js, html):
    if "toxicity-runtime-v1" in js:
        # Upgrade the installed v1 helper while preserving the live form and polling code.
        a = js.index("function runtimeKey(")
        b = js.index("function init() {", a)
        js = js[:a] + js[b:]
        js = once(js, '  $("#analysis-form").addEventListener("change", showRuntimeEstimate);\n  showRuntimeEstimate();', "")
        js = once(js, "    const analysisStarted = performance.now();\n", "")
        js = once(js, " recordRuntime(payload, analysisStarted);", "")
        html, count = re.subn(r'<p class="prompt-task-note" id="runtime-estimate"[^>]*>[^<]*</p>', "", html)
        if count != 1:
            raise ValueError("未找到旧版预计耗时提示。")
    js = once(js, "function init() {", HELPERS + "\n\nfunction init() {")
    js = once(js, "    setLoading(payload);", "    const analysisStarted = beginRuntime(payload);\n    setLoading(payload);")
    js = once(js, " renderAnalysis(data);", " renderAnalysis(data); recordRuntime(payload, analysisStarted);")
    if "async function toxicityRunWithPolling(" in js:
        js = once(js, "await toxicityRunWithPolling(payload)", "await toxicityRunWithPolling(payload, analysisStarted)")
        js = once(js, "async function toxicityRunWithPolling(payload) {",
                  "async function toxicityRunWithPolling(payload, timing = beginRuntime(payload)) {")
        if "const deadline = started +" in js:
            js = once(js, "  const started = Date.now();\n  const deadline = started +", "  const deadline = Date.now() +")
            js = once(js, "  const keyBytes =", "  const started = Date.now();\n  const keyBytes =")
        js = once(js, '正在加载模型或执行推理。已等待 ${seconds} 秒。',
                  '正在加载模型或执行推理。已等待 ${seconds} 秒。${runningEstimate(timing, payload, performance.now())}')
        for prefix in ("正在等待 GPU 分配、服务启动及 FRP 连接。", "正在等待 GPU 或启动服务。冷启动可能需要数分钟，排队时长取决于可用资源。"):
            if prefix in js:
                js = once(js, prefix, "正在等待 GPU 或启动服务，暂时无法估算剩余时间。")
                break
        js = once(js, '      toxicityLoadingMessage("正在启动后端"',
                  '      timing.mode = "startup";\n      timing.runningSince = null;\n      toxicityLoadingMessage("正在启动后端"')
        js = once(js, '      toxicityLoadingMessage("正在等待后端"',
                  '      timing.mode = "startup";\n      toxicityLoadingMessage("正在等待后端"')
    anchor = re.search(r'(<button\b[^>]*\bid="run-button"[^>]*>.*?</button>\s*</div>)(\s*</form>)', html, re.S)
    if not anchor or 'id="runtime-estimate"' in html:
        raise ValueError("无法定位运行按钮，或页面已包含预计耗时。")
    hint = f'\n          <p class="prompt-task-note" id="runtime-estimate">{INITIAL}</p>'
    html = html[:anchor.end(1)] + hint + html[anchor.end(1):]
    html, n = re.subn(r"""(<script\b[^>]*\bsrc=["'])([^"']*\bapp\.js)(?:\?[^"']*)?(["'])""",
                        r'\1\2?assets=runtime-estimate-2\3', html)
    if n != 1:
        raise ValueError("无法定位 app.js 的加载地址。")
    return js, html


def prepare(source, target):
    js, html = patch((source / "app.js").read_text(), (source / "index.html").read_text())
    target.mkdir()
    (target / "app.js").write_text(js)
    (target / "index.html").write_text(html)


def deploy():
    root = Path(tempfile.mkdtemp(prefix="frontend-runtime-", dir="/root/debug_hyx"))
    src = root / "before"
    dst = root / "after"
    src.mkdir()
    container = "toxicity-frontend"
    webroot = "/usr/share/nginx/html"
    names = ("app.js", "index.html")
    for name in names:
        subprocess.run(["docker", "cp", f"{container}:{webroot}/{name}", str(src / name)], check=True)
    if ('id="runtime-estimate"' in (src / "index.html").read_text()
            and "assets=runtime-estimate-3" in (src / "index.html").read_text()
            and "function calibratedRange(" in (src / "app.js").read_text()
            and "recordRuntime(payload, analysisStarted)" in (src / "app.js").read_text()):
        print("正式前端已有预计耗时提示。")
        return
    prepare(src, dst)
    print(f"备份目录 {src}", flush=True)

    def install(folder, name):
        command = 'set -eu; cd "$1"; tmp=$(mktemp "./.$2.XXXXXX"); cat > "$tmp"; chmod 644 "$tmp"; mv -f "$tmp" "$2"'
        with (folder / name).open("rb") as handle:
            subprocess.run(["docker", "exec", "-i", container, "sh", "-c", command, "sh", webroot, name],
                           stdin=handle, check=True)

    try:
        for name in names:
            install(dst, name)
    except (subprocess.CalledProcessError, KeyboardInterrupt):
        for name in names:
            install(src, name)
        raise
    print("正式前端已更新预计耗时提示。")


if __name__ == "__main__":
    if sys.argv[1:] == ["--deploy"]:
        deploy()
    else:
        prepare(*map(Path, sys.argv[1:]))
