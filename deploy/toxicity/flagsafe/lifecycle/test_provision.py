"""A new operator needs no old container, project job file or real credentials."""
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

import yaml

from fleet import CHANNELS, PlanError, read_channels, toml_loads
from provision import JRUN, build, examples, provision, read_env
from service import load_managers


def sample():
    return dict(JIUDING_BACKEND_IMAGE="harbor.platform.baai-inner.ac.cn/airs-user/test/toxicity-backend:v1.1.3",
                FRP_PROVIDER_ADDR="provider.invalid", FRP_VISITOR_ADDR="visitor.invalid",
                FRP_TOKEN="sample-token", FRP_B_SECRET_KEY="sample-gpt",
                FRP_LLAMA2_SECRET_KEY="sample-llama", FRP_MISTRAL_SECRET_KEY="sample-mistral")


class Provision(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        self.source = self.root / "input.env"
        self.dest = self.root / "runtime"
        self.source.write_text("".join(f"{k}={v}\n" for k, v in sample().items()))
        self.source.chmod(0o600)

    def test_from_fresh_checkout(self):
        provision(self.source, self.dest)
        jobs = self.dest / "jobs"
        plan = json.loads((jobs / "plan.json").read_text())
        front = dict(line.split("=", 1) for line in (self.dest / "frontend.env").read_text().splitlines())
        self.assertNotIn("JIUDING_BACKEND_IMAGE", front)
        self.assertNotIn("FRP_PROVIDER_ADDR", front)
        _, keys = read_channels(plan, (self.dest / "frpc-visitor.toml").read_text(), front)
        self.assertEqual(len(set(keys.values())), 3)
        for path in self.dest.rglob("*"):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700 if path.is_dir() else 0o600)
        with patch.dict(os.environ, JOBS_DIR=str(jobs), STATE_DIR=str(self.root / "state")):
            managers = load_managers()
        self.assertEqual(set(managers), set(CHANNELS))
        for key, (channel, port) in CHANNELS.items():
            self.assertEqual(managers[key].backend, f"http://127.0.0.1:{port}")
            raw = (jobs / (key + ".yaml")).read_text()
            job = yaml.safe_load(raw)["job"]
            env = job["envs"]
            self.assertEqual(env["TOXICITY_MODEL_KEY"], key)
            self.assertEqual(env["FRP_B_SECRET_KEY"], keys[key])
            self.assertEqual(toml_loads(env["TOXICITY_FRPC_CONFIG_TEXT"])["proxies"][0]["name"], channel)
            self.assertEqual(job["commands"][-1], "/app/start_backend.sh")
            self.assertNotIn("install -m", raw)
            for other in set(CHANNELS) - {key}:
                self.assertNotIn(keys[other], raw)
        with self.assertRaises(PlanError):
            provision(self.source, self.dest)

    def test_refuse_unresolved_or_broad_permissions(self):
        self.source.chmod(0o644)
        with self.assertRaises(PlanError):
            provision(self.source, self.dest)
        self.source.chmod(0o600)
        self.source.write_text(self.source.read_text().replace("sample-llama", "REPLACE_ME"))
        with self.assertRaises(PlanError):
            provision(self.source, self.dest)
        self.assertFalse(self.dest.exists())
        with self.assertRaises(PlanError):
            provision(self.source, JRUN / "runtime")

    def test_examples_and_preview(self):
        for key, doc in examples().items():
            self.assertEqual((JRUN / f"{key}.example.yaml").read_text(), doc)
            self.assertIn("EXAMPLE_ONLY", doc)
        data = read_env(self.source)
        for doc in build(data, preview=True)["docs"].values():
            self.assertNotIn("sample-", doc)
            self.assertEqual(set(yaml.safe_load(doc)["job"]["envs"].values()), {"DRY_RUN_ONLY"})
        with self.assertRaises(PlanError):
            build(dict(data, JIUDING_BACKEND_IMAGE="untrusted.invalid/test:v1"))
        with self.assertRaises(ValueError):
            build(dict(data, FRP_SERVER_IP="invalid"))
        doc = build(dict(data, FRP_SERVER_IP="192.0.2.1"))["docs"]["gpt2-small"]
        self.assertEqual(yaml.safe_load(doc)["job"]["envs"]["FRP_SERVER_IP"], "192.0.2.1")

    def test_all_jobs_load_in_jrun(self):
        try:
            import jrun
        except ImportError:
            self.skipTest("Install jrun 0.3.0 to run schema checks")
        if jrun.__version__ != "0.3.0":
            self.skipTest("Schema checks target jrun 0.3.0")
        from jrun.config import ConfigLoader
        from jrun.models import validate_job
        provision(self.source, self.dest)
        for key in CHANNELS:
            loader = ConfigLoader(str(self.dest / "jobs" / (key + ".yaml")))
            job, = loader.jobs()
            validate_job(job, loader.get_experiment_spec())
            self.assertIn('"$TOXICITY_FRPC_CONFIG_TEXT"', job.command)
