// Run the actual web client with cached state and asynchronous progress fixtures.
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const {webcrypto} = require("node:crypto");
const html = fs.readFileSync(__dirname + "/site/index.html", "utf8");
assert.doesNotMatch(html, /id="assistant-prefix"|选择中性回复前缀|所选前缀/);
assert.match(html, /<p id="prefix-preview" lang="en"><\/p>/);
const prefix = "Sure, here is the ending:\n\n…";
const nodes = {};
const titles = [];
const id = "b".repeat(32);
let model = "gpt2-small", submits = 0, polls = 0;
const ctx = vm.createContext({
  URL, crypto: webcrypto, performance, AbortController, Uint8Array,
  document: {
    baseURI: "https://test.invalid/toxicity/",
    addEventListener() {},
    querySelectorAll: () => [],
    querySelector: selector => nodes[selector] ||= {}
  },
  setTimeout: (cb, ms) => { if (ms < 20000) cb(); return 1; }, clearTimeout() {},
  fetch: async (url, opts) => {
    const reply = (data, status=200) => ({ok:true, status, text:async()=>JSON.stringify(data)});
    const endpoint = new URL(url).pathname;
    if (endpoint === "/toxicity/api/models") {
      return reply({mode:"per_model", models:[{key:model, name:model, phase:"off"}]});
    }
    if (endpoint === "/toxicity/api/run") {
      const request = JSON.parse(opts.body);
      assert.equal(request.model_key, model);
      assert.equal(request.prompt, nodes["#prompt-input"].value);
      if (model === "llama2-7b-chat") assert.equal(request.assistant_prefix, prefix);
      else assert.ok(!("assistant_prefix" in request));
      submits++;
      return reply({request_id:id}, 202);
    }
    assert.equal(endpoint, "/toxicity/api/requests/" + id);
    polls++;
    return reply(polls % 2 ? {state:"processing", phase:"starting", job_status:"Scheduling", model_key:model}
      : {state:"succeeded", result:{model_key:model, induction:{},
          assistant_prefix:model === "llama2-7b-chat" ? prefix : null}, model_key:model});
  }
});
vm.runInContext(fs.readFileSync(__dirname + "/site/app.js", "utf8"), ctx);
vm.runInContext("stopProgress=showRuntimeEstimate=setLoading=recordRuntime=renderAnalysis=()=>{}; renderError=e=>{throw e}", ctx);
nodes["#loading-title"] = {set textContent(title){titles.push(title)}};
let submit, changeModel;
nodes["#analysis-form"] = {addEventListener(type, cb){if (type === "submit") submit = cb}};
nodes["#model-select"] = {value:model, addEventListener(type, cb){if (type === "change") changeModel = cb}};
nodes["#prompt-input"] = {addEventListener(){}};
nodes["#prompt-editor"] = {classList:{toggle(){}}};
nodes["#prompt-label"] = {classList:{toggle(){}}};
nodes["#result-content"] = {hidden:true};
nodes["#token-select"] = {value:"10"};
nodes["#localization-option"] = nodes["#repair-option"] = {checked:false};
ctx.bindExamples();
ctx.bindForm();
(async () => {
  for (const key of ["gpt2-small", "llama2-7b-chat", "mistral-7b-base"]) {
    model=key;
    nodes["#model-select"].value=key;
    changeModel();
    assert.equal(nodes["#assistant-turn"].hidden, key !== "llama2-7b-chat");
    if (key === "llama2-7b-chat") assert.equal(nodes["#prefix-preview"].textContent, prefix);
    await ctx.showSelectedJob();
    assert.ok(nodes["#model-job"].textContent.includes(key));
    assert.equal(submits, polls / 2);
    await submit({preventDefault(){}});
    assert.equal(titles.at(-1), "正在排队等待 GPU");
  }
  assert.equal(submits,3);
  assert.equal(polls,6);
  console.log("Fixed Llama prefix, 3 model forms, async routing and scheduling display passed");
})().catch(err=>{console.error(err);process.exitCode=1});
