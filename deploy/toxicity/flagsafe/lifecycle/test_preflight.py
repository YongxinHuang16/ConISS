"""Execute the SSH script with the VM, Docker and jrun simulated. No network."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml
import prepare
from test_fleet import inputs


class Preflight(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base, self.plan, self.visitor, self.env = inputs()
        self.src = Path(self.tmp.name) / "source.yaml"
        self.src.write_text(yaml.safe_dump(self.base))
        self.dest = Path(self.tmp.name) / "out"
        self.run = subprocess.run
        self.script = self.run([sys.executable, "-B", prepare.__file__, "--emit"], stdout=subprocess.PIPE,
                               check=True, text=True).stdout
        self.trials = []
        self.active = 0
        self.port_reply = "closed"
        self.open_api = True
        self.new_job = False
        self.paired = True
        self.trial_model = "NVIDIA_A100-SXM4-40GB"

    def fake(self, argv, input=None, **kwargs):
        def reply(value):
            body = value if isinstance(value, str) else json.dumps(value)
            return subprocess.CompletedProcess(argv, 0, stdout=body.encode(), stderr=b"")

        if argv[:2] == ("docker", "inspect"):
            return reply("abcd" if argv[2] == prepare.FRONT else "container:abcd")
        if argv[:2] == ("docker", "exec"):
            if "wget" in argv:
                return reply(dict(job_name="flagsafe-toxicity-backend", job_status="Cancelled",
                                  active_requests=self.active, phase="off", version="1.0.3",
                                  submit_outcome_uncertain=False, shutdown_inhibited=False,
                                  job_status_stale=False, job_status_error="", waiting_for_stop=False,
                                  auto_stop_enabled=True, idle_limit_seconds=1800))
            if "printenv" in argv:
                return reply(self.env[argv[-1]])
            if argv[-1].endswith(".toml"):
                return reply(self.visitor)
            if argv[-1].endswith(".conf"):
                return reply("  proxy_pass http://127.0.0.1:8091/api/;")
            if argv[-1] == "/proc/net/tcp":
                return reply("\n".join(f"0: 0100007F:{p:04X} 00000000:0000 0A 0" for p in (7863, 7864, 7865)))
            if argv[2] == "jrun-server":
                if prepare.JRUN_PROBE in argv:
                    resource = json.loads(argv[-1])
                    self.assertEqual(set(resource), {"queue_category", "accelerator_model", "accelerator_count", "queue_name"})
                    self.assertEqual(resource["queue_name"], "auto")
                    return reply(prepare.placement_choices(self.plan) if self.paired else [])
                return reply("0.3.0")
            if "7863" in argv:
                return reply({str(p): self.port_reply for p in (7863, 7864, 7865)})
        if argv[:3] == ["docker", "exec", "-i"]:
            code = argv[-1].replace("/etc/toxicity/job.yaml", str(self.src))
            return self.run([sys.executable, "-B", "-c", code], input=input, **kwargs)
        if argv[0] == "curl":
            if argv[-1].endswith("/health"):
                return reply(dict(status="ok"))
            if argv[-1].endswith("/status"):
                name = argv[-2].split("=")[1]
                message = f"{name} Scheduling now" if self.new_job else f"No job or search matching '{name}'."
                return reply(dict(exit_code=0, stdout=message))
            if argv[-1].endswith("/openapi.json"):
                params = [dict(name="dry_run", **{"in": "query"})] if self.open_api else []
                return reply(dict(paths={"/submit": dict(post=dict(parameters=params))}))
            if argv[-1].endswith("/submit?dry_run=true"):
                job = yaml.safe_load(input)["job"]
                self.assertEqual(set(job["envs"].values()), {"DRY_RUN_ONLY"})
                name = job["name"]
                self.trials.append(name)
                return reply(dict(exit_code=0, stdout=(
                    "Auto placement: 1 start now, 0 queued\n"
                    f"  {name}: dedicated demo {self.trial_model} x1 - free cards, starts now\n"
                    f"Job: {name}\n(dry run, nothing submitted)\n")))
        self.fail("unexpected subprocess")

    def invoke(self, mode, embedded=True):
        output = io.StringIO()
        import os
        old = os.umask(0o077)
        try:
            with contextlib.redirect_stdout(output), patch("subprocess.run", side_effect=self.fake), \
                    patch("socket.gethostname", return_value="vm10-0-10-93"), patch.object(sys, "argv", ["-", mode]):
                if embedded:
                    exec(compile(self.script, "<stdin>", "exec"), {"__name__": "__main__", "__file__": "<stdin>"})
                else:
                    with patch.object(prepare, "DEST", self.dest):
                        prepare.main()
        finally:
            os.umask(old)
            self.assertNotIn("fake-", output.getvalue())
            self.assertNotIn(self.env["FRP_TOKEN"], output.getvalue())
        return output.getvalue()

    def test_streamed_check_and_dry_run_are_isolated(self):
        self.assertIn("可进入下一步核对", self.invoke("check"))
        self.assertEqual(self.trials, [])
        self.assertEqual(self.invoke("dry-run").count("预计可启动"), 3)
        self.assertEqual(len(set(self.trials)), 3)
        with self.assertRaisesRegex(SystemExit, "预检脚本不写入"):
            self.invoke("prepare")
        self.assertFalse(self.dest.exists())

    def test_older_placement_semantics_block_prepare_and_dry_run(self):
        self.paired = False
        for mode in ("check", "dry-run", "prepare"):
            with self.assertRaisesRegex(SystemExit, "配对"):
                self.invoke(mode, embedded=mode != "prepare")
        self.assertEqual(self.trials, [])
        self.assertFalse(self.dest.exists())

    def test_unlisted_pair_aborts_preview(self):
        self.trial_model = "NVIDIA_V100-PCIE-32GB"
        with self.assertRaisesRegex(SystemExit, "组合不匹配"):
            self.invoke("dry-run")
        self.assertEqual(len(self.trials), 1)

    def test_unknown_dry_run_parameter_does_not_post(self):
        self.open_api = False
        with self.assertRaisesRegex(SystemExit, "未声明 dry_run"):
            self.invoke("dry-run")
        self.assertEqual(self.trials, [])

    def test_preparation_refuses_live_or_uncertain_runtime(self):
        for key, val in [("active", 1), ("port_reply", "http 200"), ("port_reply", "unknown"), ("new_job", True)]:
            with patch.object(self, key, val), self.assertRaisesRegex(SystemExit, "尚未确认空闲"):
                self.invoke("prepare", False)
            self.assertFalse(self.dest.exists())
        self.invoke("prepare", False)
        self.assertEqual(len(list(self.dest.glob("jobs/*.yaml"))), 3)
        self.assertFalse(self.trials)
