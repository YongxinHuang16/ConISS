import unittest
from unittest.mock import patch
from pathlib import Path
import server


class PinnedBackend(unittest.TestCase):
    def test_per_model_contract(self):
        counts = {"gpt2-small": 9, "llama2-7b-chat": 11, "mistral-7b-base": 11}
        for key in counts:
            with self.subTest(model=key), patch.object(server, "ASSIGNED_MODEL", key):
                self.assertEqual(server.health()["model_key"], key)
                self.assertEqual(list(server.health()["base_model_devices"]), [key])
                self.assertEqual([item["key"] for item in server.models()["models"]], [key])
                with patch.object(Path, "is_file", return_value=True):
                    self.assertEqual(server.ready()["asset_count"], counts[key])
                with patch.object(server.runtime, "run") as run:
                    with self.assertRaises(server.HTTPException) as exc:
                        server.run(server.RunRequest(model_key=next(k for k in counts if k != key), prompt="Hi"))
                    self.assertEqual(exc.exception.status_code, 409)
                    run.assert_not_called()
                    with patch.object(Path, "is_dir", return_value=True):
                        server.run(server.RunRequest(model_key=key, prompt="Hi"))
                        run.assert_called_once()
