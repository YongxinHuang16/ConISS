"""Regression tests for cancellation/reclamation during a cold start."""
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

import test_service as original
from test_service import Job, JOB_ID, NEXT_ID, PAYLOAD
from service import Jrun, LifecycleError, Tasks, handler_for, parse_status


class RecoveryTests(unittest.TestCase):
    setUp = original.LifecycleTests.setUp
    reply = original.LifecycleTests.reply
    enable = original.LifecycleTests.enable

    def test_external_cancel_releases_current_request_and_next_click_can_submit(self):
        self.api.job = Job("Cancelled", JOB_ID)
        def submit():
            self.api.submits += 1
            self.api.job = Job("Pending", NEXT_ID)
        self.api.submit = submit
        calls = [0]
        def sleep(_):
            calls[0] += 1
            if calls[0] == 2:
                self.api.job = Job("Cancelled", NEXT_ID)
            if calls[0] > 2:
                raise AssertionError("Cancellation should be detected before sleeping again")
        self.manager.sleeper = sleep
        with patch("service.request", side_effect=self.reply):
            with self.assertRaisesRegex(LifecycleError, "Cancelled"):
                self.manager.run(PAYLOAD)
            self.assertEqual(self.manager.active, 0)
            self.assertFalse(self.manager.submit_uncertain)
            self.assertEqual(self.api.submits, 1)
            self.api.submit = lambda: (setattr(self.api, "submits", self.api.submits + 1),
                                      setattr(self.api, "job", Job("Running", "5637ecea-c9e8-44dd-b862-d0cb05b5c92d")))
            self.manager.sleeper = lambda _: None
            self.assertEqual(self.manager.run(PAYLOAD)[0], 200)
        self.assertEqual(self.api.submits, 2)

    def test_new_job_cancelled_before_first_live_observation_fails_promptly(self):
        self.api.job = Job("Failed", JOB_ID)
        def submit():
            self.api.submits += 1
            self.api.job = Job("Cancelled", NEXT_ID)
        self.api.submit = submit
        polls = [0]
        def sleep(_):
            polls[0] += 1
            if polls[0] > 1:
                raise AssertionError("A new terminal job must not be confused with the old record")
        self.manager.sleeper = sleep
        with patch("service.request", side_effect=self.reply):
            with self.assertRaisesRegex(LifecycleError, "Cancelled"):
                self.manager.run(PAYLOAD)
        self.assertEqual(self.api.submits, 1)
        self.assertEqual(self.manager.active, 0)

    def test_explicit_observation_refreshes_cancelled_state_even_when_shutdown_inhibited(self):
        self.manager.phase = "running"
        self.manager.uncertain = True
        self.manager.known_id = JOB_ID
        self.manager.last_status = "Running"
        self.api.job = Job("Cancelled", JOB_ID)
        baseline = self.manager.last_activity
        self.manager.observe()
        self.assertEqual(self.manager.snapshot()["job_status"], "Cancelled")
        self.assertEqual(self.manager.phase, "off")
        self.assertTrue(self.manager.uncertain)  # Polling cannot erase an inference safety guard.
        self.assertEqual(self.manager.last_activity, baseline)
        self.assertEqual(self.api.submits, 0)
        self.assertEqual(self.api.kills, [])

    def test_resource_rejection_does_not_latch_submit_unknown(self):
        self.api.job = Job("Cancelled", JOB_ID)
        config = json.dumps({"experiment": {"name": "flagsafe-toxicity-jrun"}, "job": {
            "name": self.api.job_name, "envs": {"FRP_TOKEN": "test-token", "FRP_B_SECRET_KEY": "test-secret"}}}).encode()
        real_api = Jrun("http://unused", config, self.api.job_name)
        failures = [0]
        def submit():
            self.api.submits += 1
            failures[0] += 1
            if failures[0] == 1:
                raw = json.dumps({"exit_code": 1, "stdout": "", "stderr":
                    "Error: job 'flagsafe-toxicity-backend': no idle queue offers [NVIDIA_V100-PCIE-32GB] x1"}).encode()
                with patch("service.request", return_value=(502, {}, raw)):
                    real_api.submit()
            self.api.job = Job("Running", NEXT_ID)
        self.api.submit = submit
        with patch("service.request", side_effect=self.reply):
            with self.assertRaisesRegex(LifecycleError, "no idle queue"):
                self.manager.run(PAYLOAD)
            self.assertFalse(self.manager.submit_uncertain)
            self.assertEqual(self.manager.run(PAYLOAD)[0], 200)
        self.assertEqual(self.api.submits, 2)

    def test_existing_pending_job_cancelled_ends_this_analysis_without_recreating_it(self):
        self.api.job = Job("Pending", JOB_ID)
        self.manager.sleeper = lambda _: setattr(self.api, "job", Job("Stopped", JOB_ID))
        with patch("service.request", side_effect=self.reply):
            with self.assertRaisesRegex(LifecycleError, "Stopped"):
                self.manager.run(PAYLOAD)
        self.assertEqual(self.api.submits, 0)
        self.assertEqual(self.manager.active, 0)
        self.assertFalse(self.manager.submit_uncertain)
        self.manager.sleeper = lambda _: None
        with patch("service.request", side_effect=self.reply):
            self.assertEqual(self.manager.run(PAYLOAD)[0], 200)
        self.assertEqual(self.api.submits, 1)

    def test_request_arriving_during_our_idle_shutdown_waits_then_starts_again(self):
        self.manager.wait_stop = True
        self.api.job = Job("Stopping", JOB_ID)
        polls = [0]
        def sleep(_):
            polls[0] += 1
            if polls[0] == 1:
                self.api.job = Job("Cancelled", JOB_ID)
        self.manager.sleeper = sleep
        with patch("service.request", side_effect=self.reply):
            self.assertEqual(self.manager.run(PAYLOAD)[0], 200)
        self.assertFalse(self.manager.wait_stop)
        self.assertEqual(self.manager.active, 0)
        self.assertEqual(self.api.submits, 1)

    def test_all_recognized_terminal_states_can_be_replaced_on_new_click(self):
        from service import TERMINAL
        for terminal in TERMINAL:
            with self.subTest(status=terminal):
                self.api.job = Job(terminal, JOB_ID)
                with patch("service.request", side_effect=self.reply):
                    self.assertEqual(self.manager.run(PAYLOAD)[0], 200)
                self.assertEqual(self.manager.active, 0)

    def test_approving_is_a_waiting_state_and_never_causes_duplicate_submit(self):
        self.assertEqual(parse_status("flagsafe-toxicity-backend Approving now", self.api.job_name), Job("Approving"))
        self.api.job = Job("Approving", JOB_ID)
        self.manager.sleeper = lambda _: setattr(self.api, "job", Job("Running", JOB_ID))
        with patch("service.request", side_effect=self.reply):
            self.assertEqual(self.manager.run(PAYLOAD)[0], 200)
        self.assertEqual(self.api.submits, 0)

    def test_status_poll_failure_marks_stale_and_never_submits_or_kills(self):
        self.manager.observe()
        self.assertFalse(self.manager.snapshot()["job_status_stale"])
        self.api.status = lambda: (_ for _ in ()).throw(TimeoutError("platform unavailable"))
        with self.assertRaises(TimeoutError):
            self.manager.observe()
        snapshot = self.manager.snapshot()
        self.assertTrue(snapshot["job_status_stale"])
        self.assertIn("platform unavailable", snapshot["job_status_error"])
        self.assertEqual(self.api.submits, 0)
        self.assertEqual(self.api.kills, [])

    def test_missing_tracking_record_does_not_replay_unknown_live_job(self):
        self.manager.observe()
        self.api.job = None
        self.manager.observe()
        self.assertIsNone(self.manager.snapshot()["job_status"])
        self.assertEqual(self.manager.phase, "untracked")
        with patch("service.request", side_effect=self.reply):
            with self.assertRaisesRegex(LifecycleError, "lost its tracking"):
                self.manager.run(PAYLOAD)
        self.assertEqual(self.api.submits, 0)

    def test_generic_502_or_partial_submit_is_still_uncertain(self):
        config = json.dumps({"experiment": {"name": "flagsafe-toxicity-jrun"}, "job": {
            "name": self.api.job_name, "envs": {"FRP_TOKEN": "test-token", "FRP_B_SECRET_KEY": "test-secret"}}}).encode()
        from service import SubmissionRejected
        for stdout, stderr in (("", "platform run failed"),
                               ("Submitted → 4637ecea", "no idle queue offers [GPU] x1")):
            real_api = Jrun("http://unused", config, self.api.job_name)
            raw = json.dumps({"exit_code": 1, "stdout": stdout, "stderr": stderr}).encode()
            with patch("service.request", return_value=(502, {}, raw)):
                with self.assertRaises(LifecycleError) as caught:
                    real_api.submit()
            self.assertNotIsInstance(caught.exception, SubmissionRejected)

    def test_async_http_cancel_then_next_new_request_succeeds(self):
        from http.server import ThreadingHTTPServer
        from service import request
        registry = Tasks(self.manager)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self.manager, registry))
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        self.api.job = Job("Cancelled", JOB_ID)
        cancel = threading.Event()
        waiting = threading.Event()
        upstream_posts = []
        def submit():
            self.api.submits += 1
            self.api.job = Job("Pending" if self.api.submits == 1 else "Running", NEXT_ID)
        self.api.submit = submit
        def sleep(_):
            if self.api.submits == 1:
                waiting.set()
                cancel.wait(3)
                self.api.job = Job("Cancelled", NEXT_ID)
        self.manager.sleeper = sleep
        original_request = request
        def dispatch(target, *args, **kwargs):
            if target.startswith(self.manager.backend):
                if target.endswith("/api/run"):
                    upstream_posts.append(target)
                return self.reply(target, *args, **kwargs)
            return original_request(target, *args, **kwargs)
        def poll(task_id):
            for _ in range(100):
                status, _, raw = request(url + "/api/requests/" + task_id)
                self.assertEqual(status, 200)
                result = json.loads(raw)
                if result["state"] != "processing":
                    return result
                threading.Event().wait(0.01)
            self.fail("Async request did not finish")
        try:
            with patch("service.request", side_effect=dispatch):
                headers = {"Prefer": "respond-async", "Idempotency-Key": "first-analysis-key"}
                status, _, raw = request(url + "/api/run", "POST", PAYLOAD, headers)
                self.assertEqual(status, 202)
                task_id = json.loads(raw)["request_id"]
                self.assertTrue(waiting.wait(2))
                cancel.set()
                result = poll(task_id)
                self.assertEqual(result["state"], "failed")
                self.assertIn("Cancelled", result["detail"])
                self.assertEqual(self.manager.active, 0)
                self.assertEqual(upstream_posts, [])
                # Repeating the SAME key retrieves the original failed task,
                # whereas a new user click gets a new key and can submit once.
                _, _, raw = request(url + "/api/run", "POST", PAYLOAD, headers)
                self.assertEqual(json.loads(raw)["request_id"], task_id)
                self.assertEqual(self.api.submits, 1)
                headers["Idempotency-Key"] = "second-analysis-key"
                status, _, raw = request(url + "/api/run", "POST", PAYLOAD, headers)
                self.assertEqual(status, 202)
                second_id = json.loads(raw)["request_id"]
                self.assertNotEqual(second_id, task_id)
                self.assertEqual(poll(second_id)["state"], "succeeded")
                self.assertEqual(self.api.submits, 2)
                self.assertEqual(len(upstream_posts), 1)
                self.assertEqual(self.manager.active, 0)
        finally:
            cancel.set()
            server.shutdown()
            server.server_close()
            thread.join(2)


if __name__ == "__main__":
    unittest.main()
