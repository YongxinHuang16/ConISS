"""Regression checks for the scheduler request generated from production YAML."""
import copy
import unittest

from job_config import update

V100 = "NVIDIA_V100-PCIE-32GB"
MODELS = [V100, "NVIDIA_H20-SXM5-96GB", "NVIDIA_H20-SXM5-141GB",
          "LC_NVIDIA_A800-SXM4-80GB", "NVIDIA_A100-SXM4-40GB"]
IMAGE = "harbor.platform.baai-inner.ac.cn/airs-user/example/toxicity-backend:v1.0.5"


class JobConfigTest(unittest.TestCase):
    def test_only_required_fields_change(self):
        for models in (MODELS, MODELS[::-1]):
            correct = [2 if m == V100 else 1 for m in models]
            for old_count in (correct, 1, [1] * len(models), [2] * len(models)):
                with self.subTest(models=models, old_count=old_count):
                    old = {"job": {"name": "flagsafe-toxicity-backend", "image": "previous",
                                   "commands": ["start"], "envs": {"sample": "local"},
                                   "resource_config": {"queue_name": "auto", "queue_category": ["idle", "dedicated"],
                                                       "accelerator_model": models, "accelerator_count": old_count,
                                                       "cpu_cores": 8, "mem_gib": 64}}}
                    if old_count != correct:
                        with self.assertRaises(ValueError):
                            update(old, IMAGE)
                        self.assertEqual(old["job"]["image"], "previous")
                        continue
                    expected = copy.deepcopy(old)
                    expected["job"]["image"] = IMAGE
                    changed = update(old, IMAGE)
                    self.assertEqual(changed, expected)
                    self.assertEqual(update(changed, IMAGE), expected)


if __name__ == "__main__":
    unittest.main()
