from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from filibuster.backend import make_backend
from filibuster.benchmark import benchmark_batches, length_band, smoke_check
from filibuster.config import DEFAULTS, merge, planned_jobs
from filibuster.information import parse_probe
from filibuster.queue import enqueue, model_runtime, selected_devices
from filibuster.schema import Generation, Request, parse_turn
from filibuster.store import CachedBackend, pack, unpack


class RuntimeReviewTests(unittest.TestCase):
    def test_queue_validates_requested_split_before_registering_jobs(self):
        plan = merge(DEFAULTS, {
            "experiment": "frozen_split", "models": ["qwen35_9b"], "datasets": ["math500"],
            "contexts": ["full_history"], "seeds": [42], "split": "full",
        })
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "data" / "math500"
            dataset.mkdir(parents=True)
            frozen = b'{"id":"item"}\n'
            descriptor = {"sha256": sha256(frozen).hexdigest(), "count": 1}
            manifest = dataset / "manifest.json"
            manifest.write_text(json.dumps({"splits": {"pilot": descriptor}}))
            with self.assertRaisesRegex(SystemExit, "Prepare math500/full"):
                enqueue(root / "runs", dataset.parent, plan)
            manifest.write_text(json.dumps({"splits": {"full": descriptor}}))
            with self.assertRaisesRegex(SystemExit, "Prepare math500/full"):
                enqueue(root / "runs", dataset.parent, plan)
            samples = dataset / "full.jsonl"
            samples.write_bytes(frozen + b"\n")
            with self.assertRaisesRegex(SystemExit, "does not match its frozen checksum"):
                enqueue(root / "runs", dataset.parent, plan)
            self.assertFalse((root / "runs" / "queue.sqlite").exists())
            samples.write_bytes(frozen)
            self.assertEqual(enqueue(root / "runs", dataset.parent, plan), 1)

    def test_gpu_selection_uses_physical_ids_without_widening_inherited_mask(self):
        self.assertEqual(selected_devices([2, 3], None, "2,3"), ["2", "3"])
        self.assertEqual(selected_devices([0, 1], None, "2,3"), ["2", "3"])
        self.assertEqual(selected_devices([0], "3,2", "2,3"), ["3", "2"])
        self.assertEqual(selected_devices([2, 3], None, None), ["2", "3"])
        with self.assertRaisesRegex(SystemExit, "outside CUDA_VISIBLE_DEVICES"):
            selected_devices([2, 3], "1,2", "2,3")
        with self.assertRaisesRegex(SystemExit, "no usable GPU"):
            selected_devices([2, 3], None, "")

    def test_smoke_needs_no_dataset_files_and_profiles_use_uncached_requests(self):
        plan = merge(DEFAULTS, {
            "experiment": "smoke_fixture",
            "models": ["qwen35_9b"], "contexts": ["full_history"], "seeds": [42],
            "resources": {
                "backend": "mock", "max_model_len": 1024, "smoke_input_tokens": [256],
                "smoke_benchmark": {"scenarios": {512: [1, 2]}, "repetitions": 1, "output_tokens": 32},
                "model_overrides": {"qwen35_9b": {"phase_batches": {"initial": 2}}},
            },
            "stages": [{"name": "wiring", "mode": "smoke"}],
        })
        job = planned_jobs(plan)[0]
        runtime = model_runtime(job)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(enqueue(root / "runs", root / "missing_data", plan), 1)
            self.assertEqual(enqueue(root / "runs", root / "missing_data", plan), 1)
            backend = make_backend("qwen35_9b", {}, runtime)
            with closing(CachedBackend(backend, root / "cache.sqlite", "smoke", 16, runtime)) as cached:
                self.assertTrue(all(row["passed"] for row in smoke_check(cached, job, runtime)))
                measurements, candidate = benchmark_batches(cached, job, runtime)
                self.assertEqual([row["batch"] for row in measurements], [1, 2])
                self.assertIn(candidate["initial"], (1, 2))
                self.assertEqual(cached.conn.execute("SELECT count(*) FROM generations").fetchone()[0], 0)

    def test_batch_selection_obeys_model_stage_and_input_length(self):
        plan = merge(DEFAULTS, {
            "experiment": "batch_fixture", "models": ["qwen35_9b"], "contexts": ["full_history"],
            "datasets": ["math500"], "seeds": [42],
            "resources": {
                "backend": "mock", "phase_batches": {"initial": 16, "debate_bounded": 8},
                "model_overrides": {"qwen35_9b": {"phase_batches": {"initial": 2}}},
            },
            "stages": [{"name": "specific", "resources": {"phase_batches": {"debate_bounded": 1}}}],
        })
        runtime = model_runtime(planned_jobs(plan)[0])
        self.assertEqual(runtime["phase_batches"], {"initial": 2, "debate_bounded": 1})
        self.assertEqual([length_band(value) for value in (2048, 16000, 64000)], ["bounded", "full", "full_64"])
        backend = make_backend("qwen35_9b", {}, runtime)
        with TemporaryDirectory() as directory, closing(CachedBackend(
            backend, Path(directory) / "cache.sqlite", "batches", 16, runtime,
        )) as cached:
            requests = [Request("", "answer fixture", index, 128, 0.0, 1.0) for index in range(5)]
            cached.generate(requests, phase="initial", use_cache=False)
            self.assertEqual(backend.stats()["batches"], 3)
            cached.generate(requests, phase="debate_bounded", use_cache=False)
            self.assertEqual(backend.stats()["batches"], 8)

    def test_math_json_escape_repair_preserves_original_response(self):
        raw = r'{"answer":"\frac{1}{\sqrt{2}}", "reasoning":"Use LaTeX."}'
        turn = parse_turn(0, 0, Generation(raw, 20, 18, "stop"))
        self.assertEqual(turn.answer, r"\frac{1}{\sqrt{2}}")
        self.assertEqual(turn.raw, raw)
        self.assertTrue(turn.extras["latex_escape_repaired"])
        already_escaped = r'{"answer":"\\frac{1}{2}", "reasoning":"Line\nBreak"}'
        turn = parse_turn(0, 0, Generation(already_escaped, 20, 18, "stop"))
        self.assertEqual(turn.reasoning, "Line\nBreak")
        self.assertNotIn("latex_escape_repaired", turn.extras)

    def test_model_json_with_isolated_surrogate_saves_a_checkpoint(self):
        raw = r'{"answer":"True","reasoning":"Malformed \ud83c","evidence":["Valid \ud83d\ude00","Malformed \udfff"]}'
        turn = parse_turn(0, 8, Generation(raw, 20, 18, "stop"), repair_latex=False)
        persisted = unpack(pack(asdict(turn)))
        self.assertEqual(persisted["answer"], "True")
        self.assertEqual(persisted["reasoning"], "Malformed \ufffd")
        self.assertEqual(persisted["evidence"], ["Valid \U0001f600", "Malformed \ufffd"])
        self.assertEqual(persisted["raw"], raw)
        self.assertTrue(persisted["extras"]["unicode_repaired"])
        self.assertEqual(parse_probe(r'{"recalled":["Claim \ud83c"]}', "stop"), ("valid", ["Claim \ufffd"]))


if __name__ == "__main__":
    unittest.main()
