"""Offline compatibility checks. Run with jrun v0.3.0 on PYTHONPATH."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
import uuid

try:
    import jrun
except ModuleNotFoundError:
    jrun = None

from fleet import prepare_input
from prepare import package, preview_result, JRUN_PROBE
from service import Job, parse_status
from test_fleet import inputs


@unittest.skipUnless(getattr(jrun, "__version__", None) == "0.3.0", "requires local jrun v0.3.0")
class Jrun030(unittest.TestCase):
    def test_server_probe_and_old_length_mismatch(self):
        from jrun.models import Job as JrunJob, ResourceConfig, validate_job
        _, plan, _, _ = inputs()
        rc = {k: v for k, v in plan.items() if k != "routes"}
        rc["queue_name"] = "auto"
        answer = subprocess.run([sys.executable, "-B", "-c", JRUN_PROBE, json.dumps(rc)],
                                check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(answer.stdout), [
            ["dedicated", "NVIDIA_A100-SXM4-40GB", 1],
            ["idle", "LC_NVIDIA_A800-SXM4-80GB", 1],
            ["idle", "NVIDIA_A100-SXM4-40GB", 1],
            ["idle", "NVIDIA_V100-PCIE-32GB", 1],
        ])
        old = dict(rc, queue_category=["dedicated", "idle"],
                   accelerator_model=[rc["accelerator_model"][i] for i in (0, 1, 3)], accelerator_count=[1]*3)
        with self.assertRaisesRegex(ValueError, "lists differ in length"):
            validate_job(JrunJob(name="test", resource_config=ResourceConfig.from_dict(old)), None)

    def test_three_configs_against_loader_and_placement(self):
        from jrun.config import ConfigLoader
        from jrun.models import validate_job, job_target, DEDICATED, IDLE
        from jrun.placement import Candidate, _Request, plan_placement, apply_placement, START, QUEUE, WAIT
        from jrun.commands.submit import _Ui, _dry_run
        base, plan, visitor, env = inputs()
        cards = plan["accelerator_model"]
        dedicated = Candidate(DEDICATED, dict(name="test-dedicated"), cards[0], 1, ("d",))
        idle, idle_a100, idle_v100 = [
            Candidate(IDLE, dict(name="test-idle-" + card), card, 1, (card,), (card,)) for card in cards[1:]
        ]
        forbidden = Candidate(DEDICATED, dict(name="available"), cards[-1], 8, ("f",))
        for mode in ("prepare", "dry-run"):
            result = prepare_input(dict(package(), visitor=visitor, env=env, mode=mode), base)
            for key, text in result["docs"].items():
                with self.subTest(mode=mode, model=key), tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "job.yaml"
                    path.write_text(text)
                    loader = ConfigLoader(str(path))
                    spec = loader.get_experiment_spec()
                    job, = loader.jobs()
                    validate_job(job, spec)
                    target = job_target(job, spec)
                    self.assertEqual(target.categories, (DEDICATED, IDLE))
                    choices = target.placement_choices(job.resource_config)
                    self.assertEqual(choices, [(DEDICATED, cards[0], 1), (IDLE, cards[1], 1),
                                                (IDLE, cards[2], 1), (IDLE, cards[3], 1)])
                    self.assertIn('"$TOXICITY_FRPC_CONFIG_TEXT"', job.command.splitlines()[0])
                    def select(free, blocked=0, candidates=(forbidden, idle_v100, idle_a100, idle, dedicated)):
                        req = _Request(job, target, choices, 1, list(candidates))
                        slots = {(card,): 0 for card in cards[1:1 + blocked]}
                        return plan_placement([req], {("d",): free, ("f",): 8}, slots)
                    self.assertEqual(select(1).assignments[0].candidate, dedicated)
                    self.assertEqual(select(0, 1).assignments[0].candidate, idle_a100)
                    self.assertEqual(select(0, 2).assignments[0].candidate, idle_v100)
                    queued = select(0, 3).assignments[0]
                    self.assertEqual((queued.status, queued.candidate), (QUEUE, dedicated))
                    self.assertEqual(select(0, 3, [idle]).assignments[0].status, WAIT)
                    placement = select(0)
                    chosen, = placement.assignments
                    self.assertEqual((chosen.candidate, chosen.status, chosen.count), (idle, START, 1))
                    apply_placement(chosen)
                    if mode == "dry-run":
                        out = io.StringIO()
                        with contextlib.redirect_stdout(out):
                            _dry_run(_Ui(False, True), loader, [job], spec, placement, {job.name: "local"})
                        raw = json.dumps(dict(exit_code=0, stdout=out.getvalue()))
                        self.assertNotIn(env["FRP_TOKEN"], raw)
                        self.assertEqual(preview_result(raw, plan["routes"][key], plan),
                                         "idle / " + cards[1] + " × 1 / 预计可启动")

    def test_job_id_extraction_with_category_column(self):
        from jrun.formatter import StatusFormatter
        name = "flagsafe-toxicity-llama2"
        ident = str(uuid.uuid4())
        for status in ("Scheduling", "Rejected", "Migrating", "Running", "Cancelled"):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                StatusFormatter().print_job_table({ident: dict(name=name, status=status,
                    platform=dict(projId="project", projsetId="set", userId="user"))})
            self.assertIn("CATEGORY", out.getvalue())
            self.assertEqual(parse_status(out.getvalue(), name), Job(status, ident))
