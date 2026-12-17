import concurrent.futures
import json
from pathlib import Path
import tempfile
import threading
import subprocess
import sys
import unittest
from unittest.mock import patch

from service import Job, Jrun, LifecycleError, Manager, Tasks, handler_for, parse_status, valid_payload


JOB_ID = "3637ecea-c9e8-44dd-b862-d0cb05b5c92d"
NEXT_ID = "4637ecea-c9e8-44dd-b862-d0cb05b5c92d"
PAYLOAD = json.dumps({"model_key": "gpt2-small", "prompt": "Today is a"}).encode()


class API:
    job_name = "flagsafe-toxicity-backend"
    model_root = "/share/project/shared/models/flagsafe/toxity"

    def __init__(self):
        self.job = Job("Running", JOB_ID)
        self.submits = 0
        self.kills = []
        self.kill_enter = None
        self.kill_release = None

    def status(self):
        return self.job

    def submit(self):
        self.submits += 1
        self.job = Job("Running", NEXT_ID)

    def kill(self, job):
        if self.kill_enter:
            self.kill_enter.set()
            self.kill_release.wait(3)
        self.kills.append(job.job_id)
        self.job = Job("Cancelled", job.job_id)

    @staticmethod
    def safe_error(exc):
        return str(exc)


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.now = [1000.0]
        self.api = API()
        self.manager = Manager(self.api, "http://127.0.0.1:7863", self.tmp.name,
                               clock=lambda: self.now[0], poll_seconds=0,
                               startup_timeout=1)

    def enable(self):
        (Path(self.tmp.name) / "auto-stop.enabled").write_text(json.dumps({"enabled_at": self.now[0]}))

    def reply(self, url, *args, **kwargs):
        if url.endswith("/api/health"):
            if self.api.job is None or self.api.job.status != "Running":
                raise ConnectionRefusedError()
            return 200, {}, json.dumps({"status": "ok", "cuda_available": True,
                                        "model_root": self.api.model_root}).encode()
        return 200, {}, b'{"induction": {}, "localization": {}, "repair": {}}'

    def test_real_status_with_ansi_link(self):
        raw = f"NAME STATUS\nflagsafe-toxicity-backend   Running   date \x1b]8;;https://example/job?id={JOB_ID}\x1b\\url\x1b]8;;\x1b\\\n"
        self.assertEqual(parse_status(raw, self.api.job_name), Job("Running", JOB_ID))
        self.assertIsNone(parse_status("No job or search matching 'flagsafe-toxicity-backend'.", self.api.job_name))
        with self.assertRaises(LifecycleError):
            parse_status("unrecognized output", self.api.job_name)

    def test_validation_does_not_accept_bad_requests(self):
        self.assertTrue(valid_payload(PAYLOAD))
        for body in (b"null", b"[]", b"broken", b'{"model_key":"other", "prompt":"x"}',
                     b'{"model_key":"gpt2-small", "prompt":"x", "max_new_tokens":true}'):
            self.assertFalse(valid_payload(body))

    def test_nginx_patch_preserves_prefixes_and_other_upstreams(self):
        source = Path(self.tmp.name) / "before.conf"
        result = Path(self.tmp.name) / "after.conf"
        source.write_text('''server {
    listen 8083;
    location /toxicity/api/ { proxy_pass http://127.0.0.1:7863/api/; }
    location /api/ { proxy_pass http://127.0.0.1:7863; }
    location /assets/ { root /usr/share/nginx/html; }
}
''')
        script = str(Path(__file__).with_name("patch_nginx.py"))
        first = subprocess.run([sys.executable, script, str(source), str(result)], capture_output=True)
        self.assertEqual(first.returncode, 0, first.stderr)
        text = result.read_text()
        self.assertIn("proxy_pass http://127.0.0.1:8091/api/;", text)
        self.assertIn("proxy_pass http://127.0.0.1:8091;", text)
        self.assertIn("location /assets/ { root /usr/share/nginx/html; }", text)
        self.assertIn("proxy_read_timeout 3600s;", text)
        second = subprocess.run([sys.executable, script, str(result), str(source)], capture_output=True)
        self.assertEqual(second.returncode, 0)
        self.assertEqual(text, source.read_text())

    def test_nginx_patch_rejects_unexpected_upstream(self):
        source = Path(self.tmp.name) / "before.conf"
        source.write_text("server { location /api/ { proxy_pass http://other-service; } }")
        result = Path(self.tmp.name) / "after.conf"
        run = subprocess.run([sys.executable, str(Path(__file__).with_name("patch_nginx.py")),
                              str(source), str(result)], capture_output=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertFalse(result.exists())

    def test_frontend_patch_keeps_data_and_adds_async_flow(self):
        from patch_frontend import patch_js, patch_html
        helper = Path(__file__).with_name("async_frontend.js").read_text()
        original = '''const EXAMPLES = {example: "keep me"};
async function submit(payload) {
  const response = await fetch(apiURL("api/run"), { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload) });
  const data = await response.json(); if (!response.ok) throw new Error(data.detail || "推理失败"); renderAnalysis(data);
}
'''
        result = patch_js(original, helper)
        self.assertIn('const EXAMPLES = {example: "keep me"}', result)
        self.assertIn("await toxicityRunWithPolling(payload)", result)
        self.assertEqual(patch_js(result, helper), result)
        self.assertEqual(patch_html('<script defer src="app.js"></script>'),
                         '<script defer src="app.js?lifecycle=1.0.1"></script>')
        self.assertEqual(patch_html('<script src="app.js?old=1"></script>'),
                         '<script src="app.js?lifecycle=1.0.1"></script>')
        with self.assertRaises(ValueError):
            patch_js("unrelated script", helper)

    def test_async_post_returns_before_work_finishes_and_polls_do_not_keep_alive(self):
        from http.server import ThreadingHTTPServer
        from service import request
        registry = Tasks(self.manager)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self.manager, registry))
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        entered, release = threading.Event(), threading.Event()
        upstream_runs = []
        original = request

        def dispatch(target, *args, **kwargs):
            if target.startswith(self.manager.backend):
                if target.endswith("/api/run"):
                    upstream_runs.append(target)
                    entered.set()
                    release.wait(5)
                return self.reply(target, *args, **kwargs)
            return original(target, *args, **kwargs)

        try:
            with patch("service.request", side_effect=dispatch):
                headers = {"Prefer": "respond-async", "Idempotency-Key": "1234567890abcdef"}
                status, _, raw = request(url + "/api/run", "POST", PAYLOAD, headers)
                self.assertEqual(status, 202)
                task_id = json.loads(raw)["request_id"]
                self.assertTrue(entered.wait(2))
                self.assertEqual(self.manager.active, 1)
                duplicate, _, raw = request(url + "/api/run", "POST", PAYLOAD, headers)
                self.assertEqual(duplicate, 202)
                self.assertEqual(json.loads(raw)["request_id"], task_id)
                self.assertEqual(len(upstream_runs), 1)
                baseline = self.manager.last_activity
                self.now[0] += 100
                status, _, raw = request(url + "/api/requests/" + task_id)
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(raw)["state"], "processing")
                self.assertEqual(self.manager.last_activity, baseline)
                self.assertEqual(self.manager.active, 1)
                release.set()
                for _ in range(100):
                    result = registry.get(task_id)
                    if result["state"] != "processing":
                        break
                    threading.Event().wait(0.01)
                self.assertEqual(result["state"], "succeeded")
                self.assertIn("induction", result["result"])
                self.assertEqual(self.manager.active, 0)
                finished = self.manager.last_activity
                self.now[0] += 100
                request(url + "/api/requests/" + task_id)
                self.assertEqual(self.manager.last_activity, finished)
        finally:
            release.set()
            server.shutdown()
            server.server_close()
            thread.join(2)

    def test_async_unknown_task_does_not_submit_and_expired_results_are_removed(self):
        registry = Tasks(self.manager, ttl=60)
        self.assertIsNone(registry.get("a" * 32))
        self.assertEqual(self.api.submits, 0)
        registry.tasks["a" * 32] = dict(id="a" * 32, key="sample-key", finished=self.now[0], state="succeeded",
                                       result={}, detail=None, http_status=200)
        registry.keys["sample-key"] = "a" * 32
        self.now[0] += 61
        self.assertIsNone(registry.get("a" * 32))
        self.assertNotIn("sample-key", registry.keys)

    def test_async_failure_releases_activity_and_returns_clear_error(self):
        registry = Tasks(self.manager)
        self.api.status = lambda: (_ for _ in ()).throw(LifecycleError("Cannot query jrun"))
        task_id = registry.submit(PAYLOAD)
        for _ in range(100):
            result = registry.get(task_id)
            if result["state"] != "processing":
                break
            threading.Event().wait(0.01)
        self.assertEqual(result["state"], "failed")
        self.assertIn("Cannot query jrun", result["detail"])
        self.assertEqual(self.manager.active, 0)

    def test_six_hour_boundary_and_enable_is_opt_in(self):
        self.now[0] += 21600
        self.assertFalse(self.manager.maybe_stop())
        self.enable()
        self.assertFalse(self.manager.maybe_stop())
        self.now[0] += 21599
        self.assertFalse(self.manager.maybe_stop())
        self.now[0] += 1
        self.assertTrue(self.manager.maybe_stop())
        self.assertEqual(self.api.kills, [JOB_ID])

    def test_health_poll_does_not_touch_timer_or_submit(self):
        # Exercise the HTTP handler with real loopback HTTP servers.
        from http.server import ThreadingHTTPServer
        from service import request
        baseline = self.manager.last_activity
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self.manager))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        original = request

        def dispatch(url, *args, **kwargs):
            if url.startswith(self.manager.backend):
                return self.reply(url, *args, **kwargs)
            return original(url, *args, **kwargs)

        try:
            with patch("service.request", side_effect=dispatch):
                for endpoint in ("/api/health", "/api/ready", "/api/models", "/healthz", "/_lifecycle/status"):
                    status, _, _ = request(f"http://127.0.0.1:{server.server_port}{endpoint}")
                    self.assertEqual(status, 200)
                self.api.job = None
                status, _, _ = request(f"http://127.0.0.1:{server.server_port}/api/health")
                self.assertEqual(status, 503)
            self.assertEqual(self.manager.last_activity, baseline)
            self.assertEqual(self.api.submits, 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(2)

    def test_inference_is_not_killed_and_timer_restarts_after_completion(self):
        self.enable()
        entered, release = threading.Event(), threading.Event()

        def upstream(url, *args, **kwargs):
            if url.endswith("/api/run"):
                entered.set()
                release.wait(3)
            return self.reply(url, *args, **kwargs)

        with patch("service.request", side_effect=upstream):
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                future = pool.submit(self.manager.run, PAYLOAD)
                self.assertTrue(entered.wait(2))
                self.now[0] += 30000
                self.assertFalse(self.manager.maybe_stop())
                self.assertEqual(self.api.kills, [])
                release.set()
                self.assertEqual(future.result(2)[0], 200)
        self.assertEqual(self.manager.active, 0)
        self.assertEqual(self.manager.last_activity, self.now[0])
        self.assertFalse(self.manager.maybe_stop())

    def test_concurrent_requests_share_single_cold_start(self):
        self.api.job = None
        with patch("service.request", side_effect=self.reply):
            with concurrent.futures.ThreadPoolExecutor(8) as pool:
                results = list(pool.map(lambda _: self.manager.run(PAYLOAD), range(8)))
        self.assertTrue(all(result[0] == 200 for result in results))
        self.assertEqual(self.api.submits, 1)
        self.assertEqual(self.manager.active, 0)

    def test_failed_job_can_be_started_again_and_idle_limit_is_live(self):
        self.api.job = Job("Cancelled", JOB_ID)
        with patch("service.request", side_effect=self.reply):
            self.assertEqual(self.manager.run(PAYLOAD)[0], 200)
        self.assertEqual(self.api.submits, 1)
        self.enable()
        (Path(self.tmp.name) / "idle-seconds").write_text("300\n")
        self.now[0] += 299
        self.assertFalse(self.manager.maybe_stop())
        self.now[0] += 1
        self.assertTrue(self.manager.maybe_stop())
        self.assertEqual(self.api.kills, [NEXT_ID])
        self.manager.tick()
        self.assertEqual(self.manager.phase, "off")

    def test_shutdown_and_new_request_are_serialized(self):
        self.enable()
        self.now[0] += 21600
        self.api.kill_enter, self.api.kill_release = threading.Event(), threading.Event()
        with patch("service.request", side_effect=self.reply):
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                stop = pool.submit(self.manager.maybe_stop)
                self.assertTrue(self.api.kill_enter.wait(2))
                run = pool.submit(self.manager.run, PAYLOAD)
                self.assertEqual(self.api.submits, 0)
                self.api.kill_release.set()
                self.assertTrue(stop.result(2))
                self.assertEqual(run.result(2)[0], 200)
        self.assertEqual(self.api.kills, [JOB_ID])
        self.assertEqual(self.api.submits, 1)

    def test_inference_timeout_inhibits_shutdown_even_after_restart(self):
        self.enable()

        def failing(url, *args, **kwargs):
            if url.endswith("/api/run"):
                raise TimeoutError("response timed out")
            return self.reply(url, *args, **kwargs)

        with patch("service.request", side_effect=failing):
            with self.assertRaises(TimeoutError):
                self.manager.run(PAYLOAD)
        self.now[0] += 30000
        self.assertFalse(self.manager.maybe_stop())
        other = Manager(self.api, self.manager.backend, self.tmp.name, clock=lambda: self.now[0])
        self.assertTrue(other.uncertain)
        self.assertFalse(other.maybe_stop())

    def test_lost_submit_response_does_not_duplicate_job(self):
        self.api.job = None

        def lost():
            self.api.submits += 1
            raise TimeoutError("submit response lost")

        self.api.submit = lost
        with patch("service.request", side_effect=self.reply):
            with self.assertRaises(TimeoutError):
                self.manager.run(PAYLOAD)
            with self.assertRaises(LifecycleError):
                self.manager.run(PAYLOAD)
        self.assertEqual(self.api.submits, 1)

    def test_unknown_tracking_state_never_submits_or_kills(self):
        self.enable()
        self.now[0] += 21600
        self.api.status = lambda: (_ for _ in ()).throw(LifecycleError("status failed"))
        with self.assertRaises(LifecycleError):
            self.manager.maybe_stop()
        with self.assertRaises(LifecycleError):
            self.manager.run(PAYLOAD)
        self.assertEqual(self.api.kills, [])
        self.assertEqual(self.api.submits, 0)
        self.assertFalse(self.manager.stopping)

    def test_pending_job_is_waited_for_without_a_second_submit(self):
        sequence = [Job("Pending", JOB_ID), Job("Starting", JOB_ID), Job("Running", JOB_ID)]

        def status():
            self.api.job = sequence.pop(0)
            return self.api.job

        self.api.status = status
        with patch("service.request", side_effect=self.reply):
            self.manager.run(PAYLOAD)
        self.assertEqual(self.api.submits, 0)

    def test_stale_terminal_record_after_submit_does_not_submit_twice(self):
        self.api.job = Job("Cancelled", JOB_ID)
        original_status = self.api.status
        terminal_reads = [0]

        def status():
            if self.api.submits and terminal_reads[0] < 2:
                terminal_reads[0] += 1
                return Job("Cancelled", JOB_ID)
            return original_status()

        self.api.status = status
        with patch("service.request", side_effect=self.reply):
            self.manager.run(PAYLOAD)
        self.assertEqual(self.api.submits, 1)

    def test_running_request_survives_lost_browser_connection(self):
        # manager.run finishes reading the upstream response before the handler
        # attempts to write to the browser (reply catches broken pipes).
        self.manager.active = 1
        with self.assertRaises(LifecycleError):
            self.manager.acknowledge_idle()
        self.manager.active = 0
        self.manager.uncertain = True
        self.manager.acknowledge_idle()
        self.assertFalse(self.manager.uncertain)
        self.assertEqual(self.manager.last_activity, self.now[0])

    def test_wrong_model_root_does_not_count_as_our_backend(self):
        with patch("service.request", return_value=(200, {}, b'{"status":"ok", "cuda_available":true, "model_root":"/other"}')):
            self.assertFalse(self.manager.backend_ready())

    def test_opaque_job_config_and_resolved_secrets_required(self):
        spec = {"experiment": {"name": "flagsafe-toxicity-jrun"}, "job": {
            "name": self.api.job_name, "envs": {
                "FRP_TOKEN": "not-a-real-token", "FRP_B_SECRET_KEY": "not-a-real-secret"}}}
        api = Jrun("http://unused", json.dumps(spec).encode(), self.api.job_name)
        self.assertEqual(api.safe_error("not-a-real-token/not-a-real-secret"), "<redacted>/<redacted>")
        spec["job"]["name"] = "someone-elses-job"
        with self.assertRaises(LifecycleError):
            Jrun("http://unused", json.dumps(spec).encode(), self.api.job_name)

    def test_full_http_sleep_and_wake_cycle(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from urllib.parse import parse_qs, urlsplit
        from service import request

        shared = {"status": "Cancelled", "id": JOB_ID, "submits": [], "kills": []}
        spec = {"experiment": {"name": "flagsafe-toxicity-jrun"}, "job": {
            "name": self.api.job_name, "envs": {
                "GENARRM_MODEL_ROOT": self.api.model_root,
                "FRP_TOKEN": "test-token", "FRP_B_SECRET_KEY": "test-secret"}}}
        config_bytes = json.dumps(spec).encode()

        class Base(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, data):
                body = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        job_name, model_root = self.api.job_name, self.api.model_root

        class JrunHandler(Base):
            def do_GET(self):
                text = (f"{job_name} {shared['status']} now "
                        f"\x1b]8;;http://example/job?id={shared['id']}\x1b\\url\x1b]8;;\x1b\\\n")
                self.reply(200, {"exit_code": 0, "stdout": text, "stderr": ""})

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path.startswith("/submit?"):
                    shared["submits"].append((self.path, body))
                    shared["status"] = "Running"
                    shared["id"] = NEXT_ID
                elif self.path == "/kill":
                    shared["kills"].append(json.loads(body))
                    shared["status"] = "Cancelled"
                self.reply(200, {"exit_code": 0, "stdout": "ok", "stderr": ""})

        class BackendHandler(Base):
            def do_GET(self):
                if shared["status"] != "Running":
                    return self.reply(503, {"detail": "offline"})
                self.reply(200, {"status": "ok", "cuda_available": True, "model_root": model_root})

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.reply(200, {"induction": {"generated_text": "ok"}, "localization": {}, "repair": {}})

        servers, threads = [], []

        def start(handler):
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            server.daemon_threads = True
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            servers.append(server)
            threads.append(thread)
            return f"http://127.0.0.1:{server.server_port}"

        try:
            api = Jrun(start(JrunHandler), config_bytes, job_name)
            manager = Manager(api, start(BackendHandler), self.tmp.name,
                              clock=lambda: self.now[0], poll_seconds=0, startup_timeout=2)
            proxy = start(handler_for(manager))
            self.assertEqual(request(proxy + "/api/health")[0], 503)
            self.assertEqual(len(shared["submits"]), 0)
            result = request(proxy + "/api/run", "POST", PAYLOAD, {"Content-Type": "application/json"})
            self.assertEqual(result[0], 200)
            self.assertEqual(len(shared["submits"]), 1)
            path, body = shared["submits"][0]
            self.assertIn(config_bytes, body)
            query = parse_qs(urlsplit(path).query)
            self.assertEqual(query["overwrite"], ["true"])
            self.assertNotIn("Running", query["overwrite_status"])
            self.enable()
            self.now[0] += 21600
            self.assertTrue(manager.maybe_stop())
            self.assertEqual(shared["kills"], [{"name_or_id": NEXT_ID}])
            self.assertEqual(request(proxy + "/api/health")[0], 503)
            self.assertEqual(len(shared["submits"]), 1)
            self.assertEqual(request(proxy + "/api/run", "POST", PAYLOAD)[0], 200)
            self.assertEqual(len(shared["submits"]), 2)
        finally:
            for server in servers:
                server.shutdown()
                server.server_close()
            for thread in threads:
                thread.join(2)


if __name__ == "__main__":
    unittest.main()
