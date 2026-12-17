const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const { webcrypto } = require("node:crypto");

async function exercise({ failOnePoll = false, nonJSON = false } = {}) {
  const calls = [];
  let polls = 0;
  const context = vm.createContext({
    crypto: webcrypto,
    Uint8Array,
    AbortController,
    document: { querySelector: () => ({ textContent: "" }) },
    apiURL: path => path,
    setTimeout: (callback, milliseconds) => { if (milliseconds < 20000) callback(); return 1; },
    clearTimeout: () => {},
    fetch: async (url, options) => {
      calls.push({ url, options });
      if (nonJSON) return { status: 504, ok: false, text: async () => "<html>Gateway Timeout</html>" };
      if (options.method === "POST") return {
        status: 202, ok: true,
        text: async () => JSON.stringify({ request_id: "a".repeat(32), state: "processing" })
      };
      polls += 1;
      if (failOnePoll && polls === 1) throw new TypeError("temporary network failure");
      return { status: 200, ok: true, text: async () => JSON.stringify(
        polls < 3 ? { state: "processing", phase: "starting" }
          : { state: "succeeded", result: { induction: { generated_text: "ok" } } }
      ) };
    }
  });
  vm.runInContext(fs.readFileSync(__dirname + "/async_frontend.js", "utf8"), context);
  const promise = vm.runInContext('toxicityRunWithPolling({model_key:"gpt2-small",prompt:"Today is a"})', context);
  if (nonJSON) {
    await assert.rejects(promise, /HTTP 504/);
  } else {
    const result = await promise;
    assert.equal(result.induction.generated_text, "ok");
    assert.equal(calls.filter(call => call.options.method === "POST").length, 1);
    assert.equal(calls[0].options.headers.Prefer, "respond-async");
    assert.match(calls[0].options.headers["Idempotency-Key"], /^[0-9a-f]{32}$/);
    assert.ok(calls.slice(1).every(call => call.url === "api/requests/" + "a".repeat(32)));
  }
}

(async () => {
  await exercise();
  await exercise({ failOnePoll: true });
  await exercise({ nonJSON: true });
  console.log("3 frontend cases passed: async completion, polling recovery without resubmit, clear non-JSON error");
})().catch(error => { console.error(error); process.exitCode = 1; });
