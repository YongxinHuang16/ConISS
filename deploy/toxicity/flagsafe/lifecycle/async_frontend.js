/* toxicity async v1: keep cold starts outside long browser HTTP requests. */
async function toxicityFetchJSON(url, options = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 20000);
  try {
    const response = await fetch(url, { ...options, signal: controller.signal, cache: "no-store" });
    const text = await response.text();
    let data;
    try { data = JSON.parse(text); }
    catch (_) { throw new Error(`接口返回 HTTP ${response.status}，响应不是 JSON。请检查平台网关连接。`); }
    return { response, data };
  } finally { clearTimeout(timer); }
}

function toxicityLoadingMessage(title, copy) {
  const titleNode = document.querySelector("#loading-title");
  const copyNode = document.querySelector("#loading-copy");
  if (titleNode) titleNode.textContent = title;
  if (copyNode) copyNode.textContent = copy;
}

async function toxicityRunWithPolling(payload) {
  if (typeof stopProgress === "function") stopProgress();
  const keyBytes = new Uint8Array(16);
  crypto.getRandomValues(keyBytes);
  const key = Array.from(keyBytes, value => value.toString(16).padStart(2, "0")).join("");
  toxicityLoadingMessage("正在提交分析", "后端离线时将自动申请 GPU，当前请求只提交一次。");
  let initial;
  for (let attempt = 0; attempt < 20; attempt++) {
    initial = await toxicityFetchJSON(apiURL("api/run"), {
      method: "POST",
      headers: { "Content-Type": "application/json", "Prefer": "respond-async", "Idempotency-Key": key },
      body: JSON.stringify(payload)
    });
    if (initial.response.status === 409 && initial.data.retryable) {
      toxicityLoadingMessage("正在等待后端", initial.data.detail);
      await new Promise(resolve => setTimeout(resolve, 3000));
      continue;
    }
    break;
  }
  if (!initial.response.ok) throw new Error(initial.data.detail || `接口 HTTP ${initial.response.status}`);
  // Retain compatibility with an already warm synchronous service.
  if (initial.response.status === 200 && initial.data.induction) return initial.data;
  const id = initial.data.request_id;
  if (!/^[0-9a-f]{32}$/.test(id || "")) throw new Error("接口未返回有效任务编号，请检查管理服务版本。");
  const started = Date.now();
  const deadline = started + 45 * 60 * 1000;
  let errors = 0;
  while (Date.now() < deadline) {
    await new Promise(resolve => setTimeout(resolve, 2000));
    let polled;
    try {
      polled = await toxicityFetchJSON(apiURL(`api/requests/${id}`));
    } catch (error) {
      if (++errors >= 6) throw new Error(`进度查询连接中断，任务可能仍在后台执行。请勿连续重提。任务编号：${id}`);
      toxicityLoadingMessage("正在恢复进度连接", "继续查询原任务，不会重新提交推理。");
      continue;
    }
    if (!polled.response.ok) throw new Error(polled.data.detail || `进度查询 HTTP ${polled.response.status}`);
    errors = 0;
    const task = polled.data;
    if (task.state === "succeeded") return task.result;
    if (task.state === "failed") throw new Error(typeof task.detail === "string" ? task.detail : "分析失败，请检查后端日志。");
    const seconds = Math.floor((Date.now() - started) / 1000);
    if (task.phase === "running") {
      toxicityLoadingMessage("正在执行分析", `任务已接收，正在加载模型或执行推理。已等待 ${seconds} 秒。`);
    } else {
      toxicityLoadingMessage("正在启动后端", `正在等待 GPU 分配、服务启动及 FRP 连接。已等待 ${seconds} 秒。`);
    }
  }
  throw new Error(`等待分析超时，任务可能仍在后台运行。请检查服务状态，勿连续重提。任务编号：${id}`);
}
