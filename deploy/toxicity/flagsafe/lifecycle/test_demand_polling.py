"""Query-count regression tests for an idle/terminated Toxicity deployment."""
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest.mock import Mock, patch

import test_service as original
from service import Job, Manager, TERMINAL, handler_for, request
from test_service import JOB_ID, NEXT_ID, PAYLOAD


class DemandPollingTests(unittest.TestCase):
    setUp = original.LifecycleTests.setUp
    enable = original.LifecycleTests.enable
    reply = original.LifecycleTests.reply

    def test_never_started_controller_does_not_query_jrun(self):
        self.enable()
        self.now[0] += 100000
        self.api.status = Mock(wraps=self.api.status)
        for _ in range(20):
            self.manager.tick()
        self.api.status.assert_not_called()

    def test_all_terminal_states_stay_quiet_after_idle_limit(self):
        for status in TERMINAL:
            with self.subTest(status=status):
                self.api.job = Job(status, JOB_ID)
                self.manager.observe()
                self.enable()
                self.now[0] += 100000
                with patch.object(self.api, "status", wraps=self.api.status) as poll:
                    for _ in range(20):
                        self.manager.tick()
                    poll.assert_not_called()
                self.assertEqual(self.api.kills, [])

    def test_running_job_is_quiet_until_idle_limit(self):
        self.manager.observe()
        self.enable()
        with patch.object(self.api, "status", wraps=self.api.status) as poll:
            for _ in range(20):
                self.manager.tick()
            poll.assert_not_called()
        self.assertEqual(self.api.kills, [])

    def test_shutdown_disabled_or_inhibited_never_background_polls(self):
        self.manager.observe()
        self.now[0] += 100000
        with patch.object(self.api, "status", wraps=self.api.status) as poll:
            self.manager.tick()
            self.enable()
            self.now[0] += 100000
            self.manager.uncertain = True
            self.manager.tick()
            poll.assert_not_called()

    def test_idle_shutdown_queries_once_and_stops_polling_after_confirmation(self):
        self.manager.observe()
        self.enable()
        self.now[0] += 100000
        with patch.object(self.api, "status", wraps=self.api.status) as poll:
            self.assertTrue(self.manager.tick())
            self.assertEqual(poll.call_count, 1)
            self.assertEqual(self.api.kills, [JOB_ID])
            self.assertTrue(self.manager.wait_stop)
            self.manager.tick()
            self.assertEqual(poll.call_count, 2)
            self.assertFalse(self.manager.wait_stop)
            self.assertEqual(self.manager.phase, "off")
            for _ in range(20):
                self.manager.tick()
            self.assertEqual(poll.call_count, 2)

    def test_active_request_owns_polling_including_shutdown_confirmation(self):
        self.manager.active = 1
        self.manager.wait_stop = True
        with patch.object(self.api, "status") as poll:
            self.manager.tick()
            poll.assert_not_called()

    def test_next_analysis_rechecks_terminal_cache_and_creates_one_job(self):
        self.api.job = Job("Cancelled", JOB_ID)
        self.manager.observe()
        with patch.object(self.api, "status", wraps=self.api.status) as poll:
            self.manager.tick()
            poll.assert_not_called()
            with patch("service.request", side_effect=self.reply):
                self.assertEqual(self.manager.run(PAYLOAD)[0], 200)
            self.assertGreaterEqual(poll.call_count, 2)
        self.assertEqual(self.api.submits, 1)
        self.assertEqual(self.manager.known_id, NEXT_ID)

    def test_restart_with_terminal_state_remains_quiet(self):
        self.api.job = Job("Cancelled", JOB_ID)
        self.manager.observe()
        restarted = Manager(self.api, self.manager.backend, self.tmp.name, clock=lambda: self.now[0])
        with patch.object(self.api, "status") as poll:
            restarted.tick()
            poll.assert_not_called()
        self.assertEqual(restarted.phase, "off")
        self.assertTrue(restarted.snapshot()["job_status_stale"])

    def test_lost_tracking_does_not_cause_continuous_idle_queries(self):
        self.manager.observe()
        self.enable()
        self.now[0] += 100000
        self.api.job = None
        with patch.object(self.api, "status", wraps=self.api.status) as poll:
            self.manager.tick()
            self.assertEqual(poll.call_count, 1)
            for _ in range(20):
                self.manager.tick()
            self.assertEqual(poll.call_count, 1)
        with patch("service.request", side_effect=self.reply):
            with self.assertRaisesRegex(Exception, "lost its tracking"):
                self.manager.run(PAYLOAD)
        self.assertEqual(self.api.submits, 0)

    def test_http_status_refresh_is_explicit_and_preserves_activity(self):
        self.manager.observe()
        initial_activity = self.manager.last_activity
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self.manager))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with patch.object(self.api, "status", wraps=self.api.status) as poll:
                for path in ("/healthz", "/_lifecycle/status", "/_lifecycle/status"):
                    self.assertEqual(request(url + path)[0], 200)
                poll.assert_not_called()
                self.api.job = Job("Cancelled", JOB_ID)
                code, _, raw = request(url + "/_lifecycle/status?refresh=1")
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(raw)["job_status"], "Cancelled")
                self.assertEqual(poll.call_count, 1)
                self.assertEqual(self.manager.last_activity, initial_activity)
                self.assertEqual(self.api.submits, 0)
                self.assertEqual(self.api.kills, [])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(2)


if __name__ == "__main__":
    unittest.main()
