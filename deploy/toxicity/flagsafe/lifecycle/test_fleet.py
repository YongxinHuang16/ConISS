"""All HTTP calls are either local loopback or intercepted. No real jobs."""
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit, parse_qs
import uuid

import yaml
from fleet import render, validate_plan, MODELS, CHANNELS, provider, prepare_input, PlanError, OVERLAY
from prepare import write_jobs, package
from service import SubmissionRejected
from service import handler_for, request, load_managers, ThreadingHTTPServer, LifecycleError

CONFIG = Path(__file__).resolve().parents[1] / "config"
IMAGE = "harbor.platform.baai-inner.ac.cn/airs-user/test/toxicity-backend:v1.1.3"
GPT, LLAMA, MISTRAL = MODELS


def inputs():
    base = yaml.safe_load((CONFIG / "job.example.yaml").read_text())
    base["job"]["envs"].update(FRP_TOKEN="local-only-test-token", FRP_PROVIDER_ADDR="provider.test",
                               FRP_B_SECRET_KEY="fake-gpt2-small",
                               TOXICITY_FRPC_CONFIG_TEXT=provider(CHANNELS[GPT][0]))
    base["job"]["image"] = IMAGE.replace("v1.1.3", "v1.0.4")
    base["job"]["resource_config"]["priority"] = "high"
    plan = yaml.safe_load((CONFIG.parent / "frontend/jrun/plan.yaml").read_text())
    front_env = dict(FRP_TOKEN="local-only-test-token", FRP_B_SECRET_KEY="fake-gpt2-small")
    visitor = '''serverPort=3000
auth.method="token"
auth.token="{{ .Envs.FRP_TOKEN }}"
'''
    for key, (channel, port) in reversed(list(CHANNELS.items())):
        value = "{{ .Envs.FRP_B_SECRET_KEY }}" if key == GPT else "fake-" + key
        visitor += f'''
[[visitors]]
type="stcp"
name="local-{port}"
serverName="{channel}"
bindAddr="127.0.0.1"
bindPort={port}
secretKey="{value}"
'''
    return base, plan, visitor, front_env


class ThreeJobs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base, self.plan, self.visitor, self.env = inputs()
        self.runtime = self.root / "runtime"
        self.docs = render(self.base, self.plan, IMAGE, self.visitor, self.env)
        write_jobs(self.runtime, self.plan, self.docs)
        self.state = self.root / "state"
        env = patch.dict(os.environ, JOBS_DIR=str(self.runtime / "jobs"), STATE_DIR=str(self.state),
                         JRUN_BASE_URL="http://jrun.local")
        env.start()
        self.addCleanup(env.stop)
        self.managers = load_managers()
        for m in self.managers.values():
            m.poll_seconds = .01
            m.startup_timeout = 3
        self.calls, self.submits, self.kills, self.jobs = [], [], [], {}
        self.pause = set()
        self.wrong = False
        upstream = patch("service.request", side_effect=self.upstream)
        upstream.start()
        self.addCleanup(upstream.stop)

    def upstream(self, url, method="GET", body=None, *args, **kwargs):
        self.calls.append(url)
        u = urlsplit(url)
        def response(data, status=200):
            return status, {}, json.dumps(data).encode()
        if u.hostname == "jrun.local":
            if u.path == "/status":
                name = parse_qs(u.query)["name_or_id"][0]
                if name not in self.jobs:
                    return response(dict(exit_code=1, stderr=f"Error: no job or search matching '{name}'."), 502)
                status, ident = self.jobs[name]
                return response(dict(exit_code=0, stdout=f"{name} {status} http://test?id={ident}"))
            if u.path == "/submit":
                job = yaml.safe_load(body.split(b"\r\n\r\n", 1)[1].split(b"\r\n--")[0])["job"]
                key = job["envs"]["TOXICITY_MODEL_KEY"]
                self.submits.append(key)
                self.jobs[job["name"]] = ("Scheduling" if key in self.pause else "Running", str(uuid.uuid4()))
                return response(dict(exit_code=0, stdout="Submitted → " + self.jobs[job["name"]][1][:8]))
            elif u.path == "/kill":
                ident = json.loads(body)["name_or_id"]
                name = next(n for n, (_, job_id) in self.jobs.items() if job_id == ident)
                self.kills.append(name)
                self.jobs[name] = "Cancelled", ident
            else:
                raise AssertionError(u.path)
            return response(dict(exit_code=0, stdout="ok"))
        key = next(k for k, route in self.plan["routes"].items() if route["port"] == u.port)
        api = self.managers[key].api
        if self.jobs.get(api.job_name, (None,))[0] != "Running":
            raise ConnectionResetError
        if u.path == "/api/health":
            return response(dict(status="ok", cuda_available=True, model_root=api.model_root,
                                 model_key=MISTRAL if self.wrong else key))
        self.assertEqual(u.path, "/api/run")
        self.assertEqual(json.loads(body)["model_key"], key)
        return response(dict(model_key=key, induction={"generated_text": "ok"}))

    def start(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self.managers))
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True).start()
        self.url = f"http://127.0.0.1:{server.server_port}"

    def fetch(self, path, model=None, async_key=None, expected=200):
        headers = {"Content-Type": "application/json"}
        if async_key:
            headers.update({"Prefer": "respond-async", "Idempotency-Key": async_key})
        body = json.dumps(dict(model_key=model, prompt="Hello")).encode() if model else None
        status, _, raw = request(self.url + path, "POST" if model else "GET", body, headers)
        self.assertEqual(status, expected, raw)
        return json.loads(raw)

    def wait_task(self, ident, value, field="state"):
        for _ in range(150):
            data = self.fetch("/api/requests/" + ident)
            if data[field] == value:
                return data
            time.sleep(.01)
        self.fail(data)

    def test_render(self):
        self.assertEqual([p.name for p in self.runtime.iterdir()], ["jobs"])
        for key, m in self.managers.items():
            doc = yaml.safe_load(m.api.config)
            job = doc["job"]
            route = self.plan["routes"][key]
            self.assertNotIn("proj_id", doc["experiment"])
            self.assertNotIn("priority", job["resource_config"])
            self.assertEqual(job["resource_config"]["accelerator_count"], [1, 1, 1, 1])
            self.assertEqual(job["resource_config"]["queue_category"], ["dedicated", "idle", "idle", "idle"])
            self.assertEqual(m.idle_limit(), 1800)
            self.assertIn('name = "' + route["channel"] + '"', job["envs"]["TOXICITY_FRPC_CONFIG_TEXT"])
            self.assertEqual(job["envs"]["FRP_B_SECRET_KEY"], "fake-" + key)
            for other in MODELS.keys() - {key}:
                self.assertNotIn("fake-" + other, self.docs[key])
            self.assertEqual((self.runtime / "jobs" / (key + ".yaml")).stat().st_mode & 0o777, 0o600)
        self.assertEqual((self.base, self.plan, self.visitor, self.env), inputs())
        with self.assertRaises(SystemExit):
            write_jobs(self.runtime, self.plan, self.docs)

    def test_overlay_and_placeholder(self):
        payload = dict(package(), visitor=self.visitor, env=self.env, mode="prepare")
        real = prepare_input(payload, self.base)
        self.assertEqual(real["image"], "toxicity-backend:v1.0.4")
        for key, doc in real["docs"].items():
            job = yaml.safe_load(doc)["job"]
            self.assertIn(OVERLAY, job["commands"][1])
            for digest in payload["hashes"].values():
                self.assertIn(digest, job["commands"][1])
            self.assertEqual(job["envs"]["TOXICITY_MODEL_KEY"], key)
        for mode in ("check", "dry-run"):
            preview = prepare_input(dict(payload, mode=mode), self.base)
            for doc in preview["docs"].values():
                self.assertEqual(set(yaml.safe_load(doc)["job"]["envs"].values()), {"DRY_RUN_ONLY"})
                self.assertNotIn("fake-", doc)
                self.assertNotIn("local-only-test-token", doc)

    def test_channel_mismatch_or_unresolved_ref_aborts(self):
        for visitor, env in [(self.visitor.replace("7864", "7866"), self.env),
                             (self.visitor.replace('type="stcp"', 'type="tcp"'), self.env),
                             (self.visitor, dict(self.env, FRP_TOKEN="other")),
                             (self.visitor, {"FRP_TOKEN": self.env["FRP_TOKEN"]}),
                             (self.visitor.replace("127.0.0.1", "0.0.0.0"), self.env)]:
            with self.assertRaises(PlanError):
                render(self.base, self.plan, IMAGE, visitor, env)
        with self.assertRaises(PlanError):
            render(self.base, dict(self.plan, accelerator_count=[1, 1, 1, 4]), IMAGE, self.visitor, self.env)

    def test_repeated_gpu_model_across_categories_only(self):
        cards = self.plan["accelerator_model"]
        self.assertEqual(cards[0], cards[2])
        validate_plan(self.plan)
        with self.assertRaisesRegex(PlanError, "aligned"):
            validate_plan(dict(self.plan, queue_category=["dedicated", "idle"]))
        with self.assertRaisesRegex(PlanError, "duplicate"):
            validate_plan(dict(self.plan, accelerator_model=cards[:-1] + [cards[2]]))
        with self.assertRaisesRegex(PlanError, "dedicated"):
            validate_plan(dict(self.plan, queue_category=["dedicated", "idle", "public", "idle"]))

    def test_definite_pre_submit_failures(self):
        api = self.managers[GPT].api
        for reason in ("no public/idle submit slot left on 'test'", "no dedicated/idle queue offers TEST x1"):
            raw = json.dumps(dict(exit_code=1, stderr="Error: job 'test': " + reason)).encode()
            with patch("service.request", return_value=(502, {}, raw)):
                with self.assertRaises(SubmissionRejected):
                    api.submit()

    def test_skip_or_unconfirmed_submission_does_not_authorize_a_kill(self):
        m = self.managers[GPT]
        skipped = json.dumps(dict(exit_code=0, stdout="Skipped " + m.api.job_name + " (status=Running).")).encode()
        with patch("service.request", return_value=(200, {}, skipped)), self.assertRaises(SubmissionRejected):
            m.api.submit()
        with patch.object(m.api, "submit", return_value={"stdout": "ok"}), self.assertRaisesRegex(
                LifecycleError, "Unconfirmed"):
            m.ensure_backend()
        self.assertTrue(m.submit_uncertain)
        self.assertIsNone(m.owned_id)
        self.assertEqual(self.kills, [])

    def test_reject_collisions_and_wrong_yaml(self):
        for field in ("channel", "port", "job_name"):
            with self.subTest(field=field):
                with patch.dict(self.plan["routes"][GPT], {field: self.plan["routes"][LLAMA][field]}):
                    with self.assertRaises(ValueError):
                        validate_plan(self.plan)
        (self.runtime / "jobs" / (GPT + ".yaml")).write_bytes(self.managers[LLAMA].api.config)
        with self.assertRaises(LifecycleError):
            load_managers()

    def test_quiet_http_and_routing(self):
        self.start()
        self.assertEqual(len(self.fetch("/api/models")["models"]), 3)
        self.assertEqual(len(self.fetch("/_lifecycle/status")["models"]), 3)
        self.fetch("/api/run", ["unknown"], expected=422)
        self.fetch("/api/health?model_key=wrong", expected=400)
        self.assertFalse(self.calls)
        self.assertEqual(self.fetch("/api/health", expected=503)["status"], "offline")
        self.assertFalse(self.submits)
        self.assertEqual(self.fetch("/api/run", GPT)["model_key"], GPT)
        self.assertEqual(self.submits, [GPT])
        self.assertEqual(self.fetch("/api/health")["models"], {GPT: True, LLAMA: False, MISTRAL: False})
        self.assertEqual(self.fetch("/api/health?model_key=" + GPT)["model_key"], GPT)
        self.assertEqual(self.fetch("/_lifecycle/status?model_key=" + LLAMA)["active_requests"], 0)
        self.assertEqual(load_managers()[GPT].owned_id, self.managers[GPT].owned_id)

    def test_queue_isolation_duplicate_and_recovery(self):
        self.start()
        self.pause.add(LLAMA)
        token = uuid.uuid4().hex
        def send(key, ident=None):
            return self.fetch("/api/run", key, ident or uuid.uuid4().hex, 202)["request_id"]
        ident = send(LLAMA, token)
        self.assertEqual(send(LLAMA, token), ident)
        self.fetch("/api/run", GPT, token, 409)
        self.wait_task(ident, "Scheduling", "job_status")
        a, b, c = send(GPT), send(MISTRAL), send(GPT)
        for key, task in ((GPT, a), (MISTRAL, b), (GPT, c)):
            self.assertEqual(self.wait_task(task, "succeeded")["result"]["model_key"], key)
        self.assertCountEqual(self.submits, list(MODELS))
        name = self.managers[LLAMA].api.job_name
        self.jobs[name] = "Cancelled", self.jobs[name][1]
        self.wait_task(ident, "failed")
        self.pause.clear()
        self.wait_task(send(LLAMA), "succeeded")
        self.assertEqual(self.submits.count(LLAMA), 2)
        self.assertFalse(self.kills)

    def test_independent_idle_and_foreign_id(self):
        self.start()
        (self.state / "auto-stop.enabled").write_text('{"enabled_at":0}')
        for key in MODELS:
            self.fetch("/api/run", key)
        gpt = self.managers[GPT]
        gpt.last_activity -= 1900
        for m in self.managers.values():
            m.tick()
        self.assertEqual(self.kills, [gpt.api.job_name])
        gpt.tick()
        self.assertEqual(gpt.phase, "off")
        llama = self.managers[LLAMA]
        llama.last_activity -= 1900
        self.jobs[llama.api.job_name] = "Running", str(uuid.uuid4())
        with self.assertRaises(LifecycleError):
            llama.tick()
        self.assertEqual(len(self.kills), 1)
        self.calls.clear()
        llama.tick()
        self.assertFalse(self.calls)

    def test_wrong_model_fails_closed(self):
        self.start()
        self.wrong = True
        self.fetch("/api/run", GPT, expected=503)
        self.assertFalse(any(url.endswith("/api/run") for url in self.calls))
        self.fetch("/api/health?model_key=" + GPT, expected=503)
