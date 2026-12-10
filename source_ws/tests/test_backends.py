import json
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from filibuster.backend import make_backend
from filibuster.contexts import make_context
from filibuster.prompts import with_history
from filibuster.schema import Request, Turn


class TokenizerFixture:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **flags):
        self.calls.append((messages, tokenize, add_generation_prompt, flags))
        return "[START] " + " ".join(message["content"] for message in messages) + " [ASSISTANT]"

    def encode(self, text, *, add_special_tokens):
        return list(range(1, 1 + len(text.split())))


class EngineFixture:
    def __init__(self, **options):
        self.options = options
        self.tokenizer = TokenizerFixture()
        self.model_config = SimpleNamespace(max_model_len=options["max_model_len"], quantization=None)
        self.llm_engine = SimpleNamespace(vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(
                max_num_seqs=options["max_num_seqs"],
                max_num_active_seqs=options.get("max_num_active_seqs"),
                max_num_batched_tokens=options["max_num_batched_tokens"],
            ),
            cache_config=SimpleNamespace(kv_cache_size_tokens=43210, kv_cache_max_concurrency=12.5),
            parallel_config=SimpleNamespace(tensor_parallel_size=options["tensor_parallel_size"]),
        ))
        self.batches = []

    def get_tokenizer(self):
        return self.tokenizer

    def generate(self, prompts, options, *, use_tqdm):
        self.batches.append((prompts, options))
        return [
            SimpleNamespace(
                prompt_token_ids=prompt["prompt_token_ids"],
                num_cached_tokens=2,
                metrics=SimpleNamespace(first_token_ts=5.0, last_token_ts=5.5,
                                        scheduled_ts=4.0, first_token_latency=1.2, num_preemptions=1),
                outputs=[SimpleNamespace(text=str(option.seed), token_ids=[1, 2],
                                         finish_reason="stop", stop_reason=2,
                                         cumulative_logprob=-2.0, logprobs=None)],
                error=None,
            )
            for prompt, option in zip(prompts, options, strict=True)
        ]

    def collective_rpc(self, name):
        return [{"method": name, "torch_peak_allocated_bytes": 100}]

    def reset_prefix_cache(self):
        return True


class BackendContractTest(unittest.TestCase):
    def test_offline_vllm_contract(self):
        models = json.loads((Path(__file__).resolve().parents[1] / "configs/models.json").read_text())
        fake_vllm = ModuleType("vllm")
        fake_vllm.LLM = EngineFixture
        fake_vllm.SamplingParams = SimpleNamespace
        fake_tf = ModuleType("transformers")
        fake_tf.AutoTokenizer = SimpleNamespace(from_pretrained=self.load_tokenizer)

        for alias, config in models.items():
            with self.subTest(model=alias), patch.dict(sys.modules, {"vllm": fake_vllm, "transformers": fake_tf}):
                backend = make_backend(alias, config, {"max_model_len": 24, "request_batch": 3, "max_num_active_seqs": 9})
                request = Request("system", "ordinary words", 7, 8, 0.7, 0.95, thinking=True)
                overflow = Request("", "history " * 23, 8, 5, 0.7, 0.95)
                last = Request("system", "ordinary words", 9, 8, 0.7, 0.95)
                count = backend.count(request)
                generations = backend.generate([request, overflow, last])
                self.assertEqual([item.text for item in generations], ["7", "", "9"])
                self.assertEqual(generations[1].finish_reason, "context_overflow")
                self.assertEqual(generations[0].input_tokens, count)
                self.assertEqual(generations[0].extra["cached_input_tokens"], 2)
                self.assertAlmostEqual(generations[0].wall_seconds, 1.7)
                batch, sampling = backend.engine.batches[0]
                self.assertEqual(len(batch), 2)
                self.assertEqual([option.seed for option in sampling], [7, 9])
                self.assertEqual([option.max_tokens for option in sampling], [8, 8])
                self.assertEqual(backend.engine.options["revision"], config["revision"])
                expected_template_flags = {"enable_thinking": True} if "thinking_switch" in config else {}
                self.assertEqual(backend.tokenizer.calls[0][-1], expected_template_flags)
                self.assertEqual(backend.stats()["gpu_memory"][0]["method"], "filibuster_memory")
                self.assertEqual(backend.capacity()["max_num_active_seqs"], 9)
                self.assertEqual(backend.capacity()["kv_cache_size_tokens"], 43210)
                self.assertEqual(backend.capacity()["kv_cache_max_concurrency"], 12.5)
                self.assertTrue(backend.clear_prefix_cache())
                if config.get("tokenizer_options"):
                    self.assertEqual(backend.tokenizer.options["revision"], config["revision"])
                    self.assertTrue(backend.tokenizer.options["fix_mistral_regex"])

    @staticmethod
    def load_tokenizer(_location, **options):
        tokenizer = TokenizerFixture()
        tokenizer.options = options
        return tokenizer

    def test_long_prompt_tokenizer_cache_is_byte_bounded(self):
        fake_vllm = ModuleType("vllm")
        fake_vllm.LLM = EngineFixture
        config = {"repo_id": "fixture", "revision": "fixed"}
        with patch.dict(sys.modules, {"vllm": fake_vllm}):
            backend = make_backend("fixture", config, {
                "max_model_len": 8192, "tokenizer_cache_requests": 128, "tokenizer_cache_bytes": 1024,
            })
            first = Request("", "source " * 48, 1, 8, 0.7, 0.95)
            second = Request("", "review " * 48, 2, 8, 0.7, 0.95)
            oversized = Request("", "history " * 1024, 3, 8, 0.7, 0.95)
            for item in (first, second, second, oversized, first):
                backend.count(item)
            self.assertLessEqual(backend._cache_bytes, 1024)
            self.assertEqual(len(backend.tokenizer.calls), 4)

    def test_exact_context_counts_and_snapshot(self):
        backend = make_backend("fixture", {"max_context": 8192}, {"backend": "mock"})
        request = Request("system", "Question:\nWhich source?\n{history}\nReply.", 7, 256, 0.7, 0.95)
        history = [
            [Turn(agent, round_index, "B", f"Earlier source fact round {round_index}, agent {agent}.")
             for agent in range(3)]
            for round_index in range(4)
        ]
        full = make_context("full_history", {"full_budget": 80}, backend)
        full_view = full.render(full.initial(), history, request, 80)
        self.assertEqual(len(full_view.turn_ids), 12)
        self.assertTrue(full_view.extra["over_budget"])
        for strategy in ("sliding_window", "recursive_summary", "retrieval_memory"):
            with self.subTest(strategy=strategy):
                manager = make_context(strategy, {"summary_update_interval": 2}, backend)
                memory = manager.initial()
                update = manager.update_request(memory, history[:2], request)
                response = backend.generate([update])[0] if update else None
                memory = manager.update(memory, history[:2], response)
                view = manager.render(manager.restore(manager.snapshot(memory)), history, request, 94)
                self.assertEqual(backend.count(with_history(request, view.text)), view.extra["input_tokens"])
                self.assertLessEqual(view.extra["input_tokens"], 94)
                if strategy == "recursive_summary":
                    self.assertEqual(view.extra["summarized_through"], 1)
                    self.assertEqual(len(view.extra["summary_input_turn_ids"]), 6)
                    self.assertTrue(view.extra["summary_present"])

    def test_extractive_context_keeps_provenance_and_reuses_compressed_text(self):
        fake_llmlingua = ModuleType("llmlingua")
        compressed = []

        class CompressorFixture:
            def __init__(self, **options):
                self.options = options

            def compress_prompt_llmlingua2(self, sources, **options):
                compressed.extend(sources)
                return {"compressed_prompt": "retained evidence"}

        fake_llmlingua.PromptCompressor = CompressorFixture
        with patch.dict(sys.modules, {"llmlingua": fake_llmlingua}):
            backend = make_backend("fixture", {}, {"backend": "mock"})
            manager = make_context("extractive_compression", {}, backend)
            request = Request("system", "Question:\nWhich source?\n{history}", 7, 256, 0.7, 0.95)
            history = [[Turn(0, 0, "A", "This source mentions a detail.")]]
            memory = manager.initial()
            for _ in range(2):
                view = manager.render(memory, history, request, 320)
                self.assertEqual(view.text, "retained evidence")
                self.assertEqual(view.turn_ids, [])
                self.assertEqual(view.extra["compressed_turn_ids"], ["0:0"])
                self.assertGreater(view.extra["compression_ratio"], 1)
            self.assertEqual(len(compressed), 1)


if __name__ == "__main__":
    unittest.main()
