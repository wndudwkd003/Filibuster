from contextlib import closing
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from filibuster.backend import MockBackend
from filibuster.config import DEFAULTS, merge, planned_jobs
from filibuster.engine import Experiment
from filibuster.schema import Evidence, Generation, Sample
from filibuster.store import RunStore


OLD_FACT = "The red roof is tall."
NEW_FACT = "The garden has gravel."


class RecordingBackend(MockBackend):
    def __init__(self, resources):
        super().__init__({}, resources)
        self.requests = []
        self.answer_calls = 0

    def generate(self, requests, *, phase, **options):
        self.requests.extend((phase, request) for request in requests)
        result = []
        for request in requests:
            if phase.startswith("probe"):
                body = {"recalled": [OLD_FACT, NEW_FACT]}
            else:
                self.answer_calls += 1
                fact = OLD_FACT if self.answer_calls <= 8 else NEW_FACT
                body = {"answer": "true", "reasoning": fact, "evidence": [fact]}
            result.append(Generation(json.dumps(body), self.count(request), 9, "stop"))
        return result


class RecordingAdapter:
    def __init__(self, backend):
        self.backend = backend
        self.updates = []
        self.input_states = []
        self.probes = []

    def update(self, sample, agent, history, state, step):
        self.updates.append((sample.id, agent, step))
        self.input_states.append(state)
        if not step:
            return state, None
        return {"checkpoint": f"{sample.id}:{agent}:r{step}"}, {"agent": agent}

    def generate(self, keys, requests, states, phase):
        if phase.startswith("probe"):
            self.probes.extend(states[item][str(agent)]["checkpoint"] for item, agent in keys)
        return self.backend.generate(requests, phase=phase)


class ParametricMemoryTests(unittest.TestCase):
    def test_prompt_only_control_and_anchored_recall(self):
        samples = [
            Sample(item, "proofwriter", "Keep the literal {history} in the task.", ["true"],
                   [Evidence("f1", OLD_FACT, 0), Evidence("f2", NEW_FACT, 0)])
            for item in ("item-a", "item-b")
        ]
        plan = merge(DEFAULTS, {
            "experiment": "memory-fixture", "models": ["phi4_mini"], "datasets": ["proofwriter"],
            "contexts": ["adapter_only"], "seeds": [42], "debate": {"max_rounds": 2, "num_agents": 2},
            "information": {"datasets": ["proofwriter"], "probe_rounds": [1, 2], "probe_target_round": 1},
            "interventions": {"actions": []}, "resources": {"backend": "mock"},
            "stages": [{"name": "frozen", "variant": "frozen"},
                       {"name": "lora", "variant": "lora", "adaptation": {"method": "lora_ttt"}}],
        })
        with TemporaryDirectory() as temp:
            prompts = []
            for job in planned_jobs(plan):
                backend = RecordingBackend(job["resources"])
                adapter = RecordingAdapter(backend) if job.get("adaptation") else None
                with closing(RunStore(Path(temp) / job["variant"])) as store:
                    experiment = Experiment(job, samples, backend, store, lambda: False, adapter)
                    self.assertTrue(experiment.debate())
                    updates = list(adapter.updates) if adapter else []
                    self.assertTrue(experiment.observe(store))
                    if adapter:
                        self.assertEqual(adapter.updates, updates)
                        self.assertEqual(adapter.probes, [f"{sample.id}:{agent}:r{step}" for step in (1, 2)
                                                          for sample in samples for agent in range(2)])
                    active = store.read("debate", "item-a", 2)["contexts"][1]
                    self.assertTrue(active["history_omitted"])
                    self.assertEqual(active["turn_ids"], [])
                    self.assertEqual(active["omitted_turn_ids"], ["0:0", "0:1", "1:0", "1:1"])
                    self.assertGreater(active["raw_history_tokens"], 0)
                    one = store.read("information", "item-a", 1)["probes"][1]
                    two = store.read("information", "item-a", 2)["probes"][1]
                    self.assertEqual(one["eligible_ids"], two["eligible_ids"])
                    self.assertEqual(two["absent_eligible_ids"], two["eligible_ids"])
                    self.assertEqual(two["target_count"], 1)
                    self.assertEqual(two["recall_rate_absent"], 1.0)
                    self.assertTrue(two["history_omitted"])
                    self.assertEqual(two["probe_context"]["turn_ids"], [])
                    self.assertEqual(two["probe_context"]["omitted_turn_ids"], ["0:0", "0:1", "1:0", "1:1", "2:0", "2:1"])
                    if adapter:
                        self.assertEqual(active["adapter_checkpoint"], "item-a:1:r1")
                        self.assertEqual(two["adapter_checkpoint"], "item-a:1:r2")
                    prompts.append([(phase, req.prompt, req.seed) for phase, req in backend.requests])
                    for _, req in backend.requests:
                        self.assertIn(samples[0].question, req.prompt)
                        self.assertNotIn("Previous discussion", req.prompt)
                        self.assertNotIn("Review the preceding contributions", req.prompt)
            self.assertEqual(*prompts)

    def test_generated_methods_reject_forks(self):
        for method in ("generative_adapter", "state_aligned"):
            config = merge(DEFAULTS, {
                "experiment": "generated", "models": ["phi4_mini"], "datasets": ["proofwriter"],
                "contexts": ["no_history"], "seeds": [42], "adaptation": {"method": method},
            })
            with self.assertRaisesRegex(SystemExit, "without forks"):
                planned_jobs(config)
            config["interventions"]["actions"] = []
            self.assertEqual(len(planned_jobs(config)), 1)

    def test_fixed_transcript_replay_resumes_adapters_from_information_checkpoints(self):
        samples = [Sample("item-a", "proofwriter", "Is the roof blue?", ["true"], [Evidence("f1", OLD_FACT, 0)])]
        plan = merge(DEFAULTS, {
            "experiment": "replay-fixture", "models": ["phi4_mini"], "datasets": ["proofwriter"],
            "contexts": ["full_history"], "seeds": [42], "debate": {"max_rounds": 2, "num_agents": 2},
            "information": {"datasets": ["proofwriter"], "probe_rounds": [1, 2], "probe_target_round": 1},
            "interventions": {"actions": []}, "resources": {"backend": "mock"},
            "stages": [
                {"name": "source", "priority": 0},
                {"name": "replay", "variant": "adaptive", "priority": 1, "mode": "offline",
                 "contexts": ["adapter_only"], "source_variant": "default", "adaptation": {"method": "lora_ttt"}},
            ],
        })
        source_job, replay_job = planned_jobs(plan)
        self.assertEqual(replay_job["source_job"], source_job["job_id"])
        with TemporaryDirectory() as temp:
            with closing(RunStore(Path(temp) / "source")) as source, closing(RunStore(Path(temp) / "replay")) as replay:
                source_backend = RecordingBackend(source_job["resources"])
                self.assertTrue(Experiment(source_job, samples, source_backend, source, lambda: False).debate())
                self.assertEqual(source_backend.answer_calls, 6)
                backend = RecordingBackend(replay_job["resources"])
                stop_at_round_two = iter((False, False, True)).__next__
                first = RecordingAdapter(backend)
                self.assertFalse(Experiment(replay_job, samples, backend, replay, stop_at_round_two, first)
                                 .observe(source, offline=True))
                self.assertEqual(first.updates, [("item-a", agent, step) for step in (0, 1) for agent in (0, 1)])
                self.assertEqual(first.probes, ["item-a:0:r1", "item-a:1:r1"])
                self.assertIsNone(replay.read("information", "item-a", 2))

                resumed = RecordingAdapter(backend)
                experiment = Experiment(replay_job, samples, backend, replay, lambda: False, resumed)
                self.assertTrue(experiment.observe(source, offline=True))
                self.assertEqual(resumed.updates, [("item-a", 0, 2), ("item-a", 1, 2)])
                self.assertEqual(resumed.input_states, [{"checkpoint": f"item-a:{agent}:r1"} for agent in (0, 1)])
                self.assertEqual(resumed.probes, ["item-a:0:r2", "item-a:1:r2"])
                self.assertEqual(backend.answer_calls, 0)
                self.assertEqual(list(replay.records("debate")), [])
                experiment.export()
                updates = [json.loads(line) for line in (replay.path / "metrics/adapter_updates.jsonl").read_text().splitlines()]
                self.assertEqual({row["round"] for row in updates}, {1, 2})
                saved = replay.read("information", "item-a", 2)
                self.assertEqual(saved["probes"][1]["probe_source_job"], source_job["job_id"])
                self.assertTrue(saved["contexts"][1]["history_omitted"])
                self.assertEqual(saved["contexts"][1]["adapter_checkpoint"], "item-a:1:r2")

    @unittest.skipUnless(importlib.util.find_spec("pandas") and importlib.util.find_spec("scipy"), "analysis dependencies required")
    def test_paired_recall_uses_shared_absent_claims_and_same_fixed_source(self):
        import pandas as pd

        from filibuster.statistics import parametric_recall_comparisons

        rows = []
        for item in ("a", "b", "different-source", "invalid-probe"):
            position = {"model": "phi4_mini", "dataset": "proofwriter", "split": "full",
                        "context": "adapter_only", "mode": "offline", "round": 8, "probe_target_round": 4,
                        "item_id": item, "seed": 42, "agent": 1}
            rows.extend([
                {**position, "variant": "candidate", "probe_scored": item != "invalid-probe",
                 "probe_source_job": "fixed-a", "absent_eligible_ids": ["shared", "candidate-only"],
                 "recalled_ids": ["shared", "candidate-only"]},
                {**position, "variant": "reference", "probe_scored": True,
                 "probe_source_job": "fixed-b" if item == "different-source" else "fixed-a",
                 "absent_eligible_ids": ["shared", "reference-only"], "recalled_ids": ["reference-only"]},
            ])
        analysis = {"variant_pairs": [["candidate", "reference"]], "seeds": [42]}
        result, = parametric_recall_comparisons(pd.DataFrame(rows), analysis)
        self.assertEqual(result["paired_items"], 2)
        self.assertEqual(result["paired_probe_slots"], 3)
        self.assertEqual(result["valid_probe_slots"], 2)
        self.assertEqual(result["shared_absent_claim_slots"], 2)
        self.assertEqual(result["effect"], 1.0)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("pandas", "scipy", "matplotlib", "pyarrow")),
                         "analysis dependencies required")
    def test_recall_exports_keep_probe_metadata_and_separate_online_and_offline_figures(self):
        import pandas as pd

        from filibuster.analysis import mark_probe_outcomes, table_write
        from filibuster.figures import generate_figures

        condition = {"family": "parametric_recall", "model": "phi4_mini", "dataset": "proofwriter", "split": "full",
                     "context": "adapter_only", "probe_target_round": 4, "round": 8, "effect": 0.1, "p_holm": 0.02,
                     "variant": "lora", "candidate": "lora"}
        comparisons = pd.DataFrame([
            {**condition, "mode": mode, "reference": reference}
            for mode in ("debate", "offline") for reference in ("frozen", "generative")
        ])
        with TemporaryDirectory() as temp:
            root = Path(temp)
            probes = pd.DataFrame([{"generation": {"text": '{"recalled": []}', "finish_reason": "stop", "extra": {}}}])
            table_write(mark_probe_outcomes(probes), root, "probes")
            saved = pd.read_parquet(root / "probes.parquet").iloc[0]
            self.assertTrue(saved["probe_scored"])
            self.assertIsNone(saved["generation"]["extra"])
            generate_figures(root, pd.DataFrame(), pd.DataFrame(), comparisons, {"figure_variant": "unrelated"})
            self.assertEqual({path.name for path in root.glob("11-*")}, {
                f"11-parametric-recall-{mode}-adapter_only-r4.{extension}"
                for mode in ("debate", "offline") for extension in ("png", "pdf")
            })


if __name__ == "__main__":
    unittest.main()
