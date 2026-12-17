"""Offline regression checks; no actual GPU allocation or weights."""
import threading
import unittest
from unittest.mock import Mock, patch
import torch
import server

class Placement(unittest.TestCase):
    def runtime(self, n=2, name="Tesla V100-PCIE-32GB"):
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(torch.cuda, "device_count", return_value=n), patch.object(torch.cuda, "get_device_name", return_value=name):
            r = server.Runtime()
        r.build_model = Mock(side_effect=lambda *args: object())
        r.release = lambda entries, device: entries.clear()
        return r

    def setUp(self):
        for name, val in [("is_available", True), ("mem_get_info", (26 * 1024**3, 32 * 1024**3))]:
            p = patch.object(torch.cuda, name, return_value=val)
            p.start()
            self.addCleanup(p.stop)

    def test_switch_and_aux(self):
        r = self.runtime()
        llama = r.acquire("base","llama2-7b-chat")
        mistral = r.acquire("base","mistral-7b-base")
        self.assertIs(llama, r.acquire("base","llama2-7b-chat"))
        self.assertIsNotNone(r.acquire("base","gpt2-small"))
        self.assertIs(llama, r.acquire("base","llama2-7b-chat"))
        r.acquire("locator","llama2-7b-chat")
        self.assertEqual(set(r.slots["cuda:0"]), {("locator","llama2-7b-chat")})
        r.acquire("repair","llama2-7b-chat")
        self.assertIs(mistral, r.acquire("base","mistral-7b-base"))
        self.assertEqual(r.build_model.call_count,5)

    def test_single(self):
        r = self.runtime(1)
        first = r.acquire("base","llama2-7b-chat")
        r.acquire("base","mistral-7b-base")
        self.assertIsNot(first, r.acquire("base","llama2-7b-chat"))
        self.assertEqual(list(r.slots),["cuda:0"])
        r.warm_other_card("gpt2-small")
        self.assertFalse(r.prefetch_started)

    def test_non_v100_single_gpu(self):
        for name in ("NVIDIA H20", "NVIDIA A800-SXM4-80GB", "NVIDIA A100-SXM4-40GB"):
            r = self.runtime(1, name)
            self.assertFalse(r.dual)
            self.assertEqual(r.device_for("mistral-7b-base"), "cuda:0")
        self.assertFalse(self.runtime(2, "NVIDIA H20").dual)

    def test_retry_weight_oom(self):
        r = self.runtime()
        first = r.acquire("base","gpt2-small")
        r.build_model.side_effect = [torch.cuda.OutOfMemoryError(), object()]
        self.assertIsNot(first,r.acquire("base","llama2-7b-chat"))
        self.assertEqual(set(r.slots["cuda:0"]),{("base","llama2-7b-chat")})

    def test_prefetch_race(self):
        r = self.runtime()
        entered, release = threading.Event(), threading.Event()
        obj = object()
        def build(kind, key, device):
            self.assertEqual((kind,key,device),("base","mistral-7b-base","cuda:1"))
            entered.set()
            assert release.wait(3)
            return obj
        r.build_model.side_effect = build
        r.warm_other_card("llama2-7b-chat")
        self.assertTrue(entered.wait(3))
        r.warm_other_card("llama2-7b-chat")
        release.set()
        self.assertIs(r.acquire("base","mistral-7b-base"),obj)
        self.assertEqual(r.build_model.call_count,1)

    def test_skip_prefetch_on_low_memory(self):
        r = self.runtime()
        with patch.object(torch.cuda,"mem_get_info",return_value=(10 * 1024**3,32 * 1024**3)):
            r.acquire("base","llama2-7b-chat",prefetch=True)
        r.build_model.assert_not_called()

    def test_build_uses_pinned_devices(self):
        r = self.runtime()
        with patch.object(server.AutoTokenizer,"from_pretrained"), patch.object(server.AutoModelForCausalLM,"from_pretrained") as model:
            server.Runtime.build_model(r,"base","mistral-7b-base",r.device_for("mistral-7b-base"))
            self.assertEqual(model.call_args.kwargs["device_map"],{"":"cuda:1"})

if __name__ == "__main__":
    unittest.main()
