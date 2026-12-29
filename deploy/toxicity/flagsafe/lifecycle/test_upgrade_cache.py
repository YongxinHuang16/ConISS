import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import yaml

from fleet import render, validate_job, validate_plan
from prepare import package, write_jobs
from test_fleet import inputs
from upgrade_cache import MODELS, NEW, OLD, convert, require_inactive


class Upgrade(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source, self.dest = Path(tmp.name) / "old", Path(tmp.name) / "new"
        base, plan, visitor, env = inputs()
        plan["overlay_sha256"] = package()["hashes"]
        plan["overlay_sha256"]["server.py"] = hashlib.sha256(b"previous backend").hexdigest()
        docs = render(base, plan, base["job"]["image"], visitor, env)
        write_jobs(self.source, plan, {k: v.replace(NEW, OLD) for k, v in docs.items()})

    def test_new_code_only(self):
        source = self.source / "jobs"
        before = {p.name: p.read_bytes() for p in source.iterdir()}
        convert(source, self.dest)
        self.assertEqual(before, {p.name: p.read_bytes() for p in source.iterdir()})
        plan = json.loads((self.dest / "jobs/plan.json").read_text())
        validate_plan(plan)
        self.assertEqual(plan["overlay_sha256"], package()["hashes"])
        for key in MODELS:
            path = self.dest / "jobs" / (key + ".yaml")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            doc = yaml.safe_load(path.read_bytes())
            validate_job(doc["job"], key, plan)
            old = yaml.safe_load(before[path.name])
            old["job"]["commands"][1] = doc["job"]["commands"][1]
            self.assertEqual(old, doc)
        with self.assertRaises(SystemExit):
            convert(source, self.dest)

    def test_does_not_upgrade_unexpected_templates_or_paths(self):
        bad = self.source / "jobs/mistral-7b-base.yaml"
        bad.write_text(bad.read_text().replace(OLD, "/other/source/"))
        with self.assertRaises(SystemExit):
            convert(self.source / "jobs", self.dest)
        self.assertFalse(self.dest.exists())

    def test_activation_and_rollback_require_inactive_fresh_status(self):
        for version in ("1.1.2", "1.1.3"):
            snapshot = dict(mode="per_model", version=version, models={
                k: dict(model_key=k, phase="off", active_requests=0, job_status="Cancelled",
                        job_id="old", owned_job_id="old", job_status_error="", job_status_stale=False,
                        waiting_for_stop=False, shutdown_inhibited=False, submit_outcome_uncertain=False)
                for k in MODELS})
            require_inactive(snapshot, version)
            for field, val in (("job_status", "Running"), ("job_status", None), ("active_requests", 1),
                               ("waiting_for_stop", True), ("shutdown_inhibited", True),
                               ("job_status_stale", True), ("submit_outcome_uncertain", True)):
                item = snapshot["models"][MODELS[-1]]
                old = item[field]
                item[field] = val
                with self.assertRaises(SystemExit):
                    require_inactive(snapshot, version)
                item[field] = old
