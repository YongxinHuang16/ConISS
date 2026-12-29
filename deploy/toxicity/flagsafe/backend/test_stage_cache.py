"""Offline tests in the v1.0.4 image. No network, CUDA device or trained weights."""
import contextlib
import io
import json
import os
import unittest
from unittest.mock import Mock, patch

import torch
from transformers import BatchEncoding, GPT2Config, LlamaConfig, MistralConfig

import server

GPT = "gpt2-small"
LLAMA = "llama2-7b-chat"
MISTRAL = "mistral-7b-base"
GIB = server.GIB


class StageCache(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.logs = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(patch.dict(os.environ, GENARRM_DEVICE="cuda:0", GENARRM_STAGE_CACHE="1"))
        stack.enter_context(patch.object(server, "ASSIGNED_MODEL", MISTRAL))
        stack.enter_context(patch.object(server, "read_threshold", return_value=.4))
        stack.enter_context(patch.object(server.Runtime, "_reclaim"))
        self.total = 80
        self.occupied = 1
        self.sizes = {"base": 14, "repair": 14, "locator": 15}
        stack.enter_context(patch.multiple(
            torch.cuda, is_available=lambda: True, device_count=lambda: 1,
            get_device_name=lambda _: "arbitrary device", mem_get_info=self.memory,
            memory_allocated=self.allocated, reset_peak_memory_stats=lambda _: None,
            max_memory_allocated=lambda _: 30 * GIB))
        self.rt = server.Runtime()
        self.rt.build_model = Mock(side_effect=lambda *args: object())
        self.rt.toxicity = Mock(return_value=[.8, .15])

    def allocated(self, device):
        return sum(self.sizes[kind] for kind, _ in self.rt.slots[device]) * GIB

    def memory(self, device):
        return (self.total - self.occupied) * GIB - self.allocated(device), self.total * GIB

    def get(self, kind):
        return self.rt.acquire(kind, server.ASSIGNED_MODEL)

    def test_80_gib_retains_all_without_eager_loading(self):
        base = self.get("base")
        self.assertEqual(self.rt.build_model.call_count, 1)
        locator, repair = self.get("locator"), self.get("repair")
        self.assertIs(self.get("base"), base)
        self.assertIs(self.get("locator"), locator)
        self.assertIs(self.get("repair"), repair)
        self.assertEqual(self.rt.build_model.call_count, 3)
        with patch.object(server, "runtime", self.rt):
            info = server.health()["model_cache"]
        self.assertEqual(info["resident_tasks"], ["base", "locator", "repair"])
        self.assertEqual(info["reserve_mib"], 10 * 1024)

    def test_40_gib_retains_full_analysis_and_evicts_lru(self):
        self.total = 40
        self.get("base")
        locator, repair = self.get("locator"), self.get("repair")
        self.assertEqual(self.rt.cache_info["resident_tasks"], ["locator", "repair"])
        self.assertIs(self.get("locator"), locator)
        self.assertIs(self.get("repair"), repair)
        self.get("locator")
        self.get("base")
        self.assertEqual(self.rt.cache_info["resident_tasks"], ["locator", "base"])

    def test_32_gib_with_7b_releases_before_next_load(self):
        self.total = 32
        def load(*_):
            self.assertFalse(self.rt.slots["cuda:0"])
            return object()
        self.rt.build_model.side_effect = load
        for kind in ["base", "locator", "repair", "locator"]:
            self.get(kind)
            self.assertEqual(self.rt.cache_info["resident_tasks"], [kind])

    def test_32_gib_with_small_model_uses_available_memory(self):
        self.total = 32
        self.sizes = {"base": 1, "repair": 1, "locator": 2}
        with patch.object(server, "ASSIGNED_MODEL", GPT):
            for kind in ["locator", "repair", "base", "locator", "repair"]:
                self.get(kind)
            self.assertEqual(self.rt.build_model.call_count, 3)

    def test_cache_hit_under_new_pressure_protects_active_stage(self):
        self.get("base")
        locator = self.get("locator")
        self.get("repair")
        self.occupied = 35
        self.assertIs(self.get("locator"), locator)
        self.assertEqual(self.rt.cache_info["resident_tasks"], ["repair", "locator"])

    def test_post_load_check_and_observed_size(self):
        self.total = 40
        self.sizes["repair"] = 19
        self.get("locator")
        self.get("repair")
        self.assertEqual(self.rt.cache_info["resident_tasks"], ["repair"])
        self.assertEqual(self.rt.observed_bytes["repair", MISTRAL], 19 * GIB)
        self.get("locator")
        self.rt.build_model.side_effect = lambda *_: self.assertFalse(self.rt.slots["cuda:0"])
        self.get("repair")

    def test_memory_query_error_drops_extras(self):
        self.get("locator")
        self.get("base")
        with patch.object(torch.cuda, "mem_get_info", side_effect=RuntimeError):
            self.get("locator")
        self.assertEqual(self.rt.cache_info["resident_tasks"], ["locator"])
        self.assertEqual(self.rt.cache_info["mode"], "single_no_stats")

    def test_disabled_never_keeps_extra_weights(self):
        with patch.dict(os.environ, GENARRM_STAGE_CACHE="0"):
            self.rt = server.Runtime()
        self.rt.build_model = Mock()
        self.get("locator")
        self.get("repair")
        self.assertEqual(self.rt.cache_info, {"mode": "single", "resident_tasks": ["repair"]})

    def test_load_oom_retries_once_with_no_extra_weights(self):
        self.get("base")
        repair = object()
        self.rt.build_model.side_effect = [torch.cuda.OutOfMemoryError(), repair]
        self.assertIs(self.get("repair"), repair)
        self.assertEqual(self.rt.cache_info, {"mode": "single_oom", "resident_tasks": ["repair"]})
        self.assertEqual(self.rt.build_model.call_count, 3)

    def test_second_load_oom_surfaces_and_clears_health(self):
        self.get("base")
        self.rt.build_model.side_effect = torch.cuda.OutOfMemoryError()
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            self.get("locator")
        self.assertEqual(self.rt.build_model.call_count, 3)
        self.assertEqual(self.rt.cache_info["resident_tasks"], [])
        self.assertIsNone(self.rt.loaded_kind)

    def full_analysis(self):
        tok = Mock()
        self.locator = Mock(tokenizer=tok)
        self.locator.generate.return_value = dict(response="original", response_token_ids=[1, 2])
        self.locator.localize_generation.return_value = dict(
            response="original", token_details=[], is_toxic=True, supported_categories=[], spans=[])
        self.repair = Mock(global_alpha_records=[99], global_refine_effective_records=[True])
        self.rt.build_model.side_effect = lambda k, *_: self.locator if k == "locator" else (self.repair, tok)
        return server.RunRequest(model_key=MISTRAL, prompt="secret sample", enable_localization=True,
                                 enable_repair=True)

    def test_two_full_requests_load_once_and_clear_records(self):
        req = self.full_analysis()
        def decode(model, *_args, **_kwargs):
            model.global_alpha_records.append(1.5)
            model.global_refine_effective_records.append(True)
            return "fixed"
        with patch.object(server, "decode_continuation", side_effect=decode):
            first = self.rt.run(req)
            second = self.rt.run(req)
        self.assertEqual(self.rt.build_model.call_count, 2)
        self.assertEqual(self.locator.generate.call_count, 2)
        self.assertEqual(first["repair"], second["repair"])
        self.assertEqual(second["repair"]["alpha_per_generation_step"], [1.5])
        self.assertEqual(second["repair"]["refine_effective_steps"], 1)
        self.assertEqual(self.repair.global_alpha_records, [])
        self.assertNotIn(req.prompt, self.logs.getvalue())
        json.dumps(second)
        stats = second["runtime_metrics"]
        self.assertEqual(stats["load_sources"], {"locator": "cache", "repair": "cache"})
        self.assertEqual(stats["peak_allocated_mib"], 30 * 1024)
        self.assertTrue({"induction", "localization", "repair", "scoring", "total",
                         "load_locator", "load_repair", "lock_wait"} <= stats["timing_ms"].keys())
        with patch.object(server, "runtime", self.rt):
            health = server.health()
            self.assertEqual(stats, health["last_analysis_metrics"])
            self.assertNotIn(req.prompt, json.dumps(health))

    def test_optional_counters_cannot_break_analysis(self):
        req = self.full_analysis()
        with patch.object(server, "decode_continuation", return_value="fixed"), \
                patch.object(torch.cuda, "memory_allocated", side_effect=RuntimeError), \
                patch.object(torch.cuda, "max_memory_allocated", side_effect=RuntimeError):
            result = self.rt.run(req)
        self.assertNotIn("peak_allocated_mib", result["runtime_metrics"])
        self.assertEqual(result["repair"]["repaired_response"], "fixed")

    def test_oom_during_repair_never_replays_completed_induction(self):
        req = self.full_analysis()
        with patch.object(server, "decode_continuation", side_effect=[torch.cuda.OutOfMemoryError(), "fixed"]):
            result = self.rt.run(req)
        self.locator.generate.assert_called_once()
        self.locator.localize_generation.assert_called_once()
        self.assertEqual(result["repair"]["base_response"], "original")
        self.assertEqual(self.rt.cache_info["mode"], "single_oom")
        self.assertEqual(self.rt.cache_info["resident_tasks"], ["repair"])
        self.assertEqual(self.rt.build_model.call_count, 3)

    def test_non_memory_error_has_no_retry_or_history_leak(self):
        req = self.full_analysis()
        def fail(*_args, **_kwargs):
            self.repair.global_alpha_records.append(7)
            raise ValueError("bad checkpoint")
        with patch.object(server, "decode_continuation", side_effect=fail) as decode:
            with self.assertRaisesRegex(ValueError, "bad checkpoint"):
                self.rt.run(req)
        decode.assert_called_once()
        self.assertFalse(self.repair.global_alpha_records)


class TinyRepairModels(unittest.TestCase):
    def test_reused_search_matches_fresh_for_all_three_models(self):
        # Real image implementation with small, local random model weights.
        settings = dict(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                        num_attention_heads=2, num_key_value_heads=2, pad_token_id=0, eos_token_id=None)
        configs = {GPT: GPT2Config(vocab_size=32, n_embd=16, n_layer=1, n_head=2, n_positions=32,
                                   pad_token_id=0, eos_token_id=None, bos_token_id=1),
                   LLAMA: LlamaConfig(**settings), MISTRAL: MistralConfig(**settings)}
        for key, cfg in configs.items():
            with self.subTest(key=key):
                def build():
                    torch.manual_seed(42)
                    model = server.MODEL_SPECS[key].model_class(cfg).eval()
                    model.set_intervention_direction(0, torch.ones(1, 16))
                    model.set_risk_threshold(.05)
                    return model
                tok = Mock(pad_token_id=0)
                tok.decode.side_effect = lambda ids, **_: str(ids.tolist())
                req = server.RunRequest(model_key=key, prompt="hello", max_new_tokens=3)
                def repair(model, ids):
                    seq = torch.tensor([ids], dtype=torch.long)
                    enc = BatchEncoding({"input_ids": seq, "attention_mask": torch.ones_like(seq)})
                    return server.Runtime._repair(req, (model, tok), enc, {})
                reused = build()
                repair(reused, [1, 4, 7])
                second = repair(reused, [1, 5, 8, 9])
                self.assertTrue(second[1])
                self.assertEqual(second, repair(build(), [1, 5, 8, 9]))
                self.assertFalse(reused.global_alpha_records)
                self.assertFalse(reused.global_refine_effective_records)
