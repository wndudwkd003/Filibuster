import hashlib
import importlib.util
import json
import subprocess
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from filibuster.config import DEFAULTS, merge, planned_jobs
from filibuster.data import assign_agents
from filibuster.schema import Evidence, Sample
from filibuster.store import RunStore


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class PipelineTests(unittest.TestCase):
    def test_truncated_json_diagnosis_only_recovers_a_complete_first_answer(self):
        from filibuster.review import answer_prefix

        self.assertEqual(answer_prefix('{\"answer\": \"True\", \"reasoning\": \"Closing'), "True")
        self.assertEqual(answer_prefix('{\"answer\": \"Tr'), "")
        self.assertEqual(answer_prefix('{\"reasoning\": \"discussion\", \"answer\": \"True\"'), "")
        self.assertEqual(answer_prefix('{\"answer\": 12'), "")
        self.assertEqual(answer_prefix('{\"answer\": 12, \"reasoning\": \"explaining'), "12")

    def test_queue_saves_shared_initials_and_replays_fixed_history(self):
        with TemporaryDirectory(prefix="filibuster-integration-") as temporary:
            root = Path(temporary)
            data = root / "data" / "hiddenbench"
            data.mkdir(parents=True)
            samples = [
                Sample(
                    str(index), "hiddenbench", "Where should the group meet?\nA. Museum\nB. Park\nC. Library",
                    ["Museum"],
                    [Evidence("h1", "The museum opens at eight.", 0),
                     Evidence("h2", "The park closes early.", 1), Evidence("h3", "The library is unavailable.", 2)],
                    {"choices": ["Museum", "Park", "Library"]},
                )
                for index in range(2)
            ]
            dataset = data / "pilot.jsonl"
            dataset.write_text("".join(json.dumps(asdict(sample)) + "\n" for sample in samples))
            (data / "manifest.json").write_text(json.dumps({
                "splits": {"pilot": {"sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(), "count": len(samples)}},
            }))
            plan = merge(DEFAULTS, {
                "experiment": "fixture", "models": ["qwen35_9b"], "datasets": ["hiddenbench"],
                "seeds": [42], "debate": {"max_rounds": 2, "checkpoints": [0, 1, 2]},
                "analysis": {"primary_rounds": [1, 2], "bootstrap": 100},
                "information": {"probe_rounds": [1, 2]}, "interventions": {"rounds": [1, 2]},
                "generation": {"max_new_tokens": 256},
                "context_settings": {"budget": 350, "summary_update_interval": 1, "summary_max_tokens": 48},
                "resources": {"backend": "mock", "request_batch": 64, "max_model_len": 2048},
                "stages": [
                    {"name": "online", "priority": 0},
                    {"name": "raw_replay", "mode": "offline", "priority": 10},
                    {"name": "baselines", "mode": "baselines", "priority": 20, "contexts": ["full_history"]},
                ],
            })
            from filibuster import queue

            runs = root / "runs"
            queue.enqueue(runs, data.parent, plan)
            queue.set_pause(runs, True)
            self.assertEqual({row["status"] for row in queue.statuses(runs)}, {"pending"})
            queue.set_pause(runs, False)
            executed = subprocess.run(
                queue.cli_command(runs, data.parent, "run", "--experiment", "fixture"),
                capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(executed.returncode, 0, executed.stdout + executed.stderr + "\n" + "\n".join(
                path.read_text() for path in (runs / "fixture" / "logs").glob("*")
            ))
            report = (runs / "fixture" / "progress.md").read_text()
            self.assertIn("작업 7/7 완료", report)
            self.assertIn("72/72 (100.0%)", report)
            performance = (runs / "fixture" / "performance.md").read_text()
            for label in ("정확도", "보존", "추가 토론 대비", "self_consistency"):
                self.assertIn(label, performance)
            self.assertFalse(list((runs / "fixture" / "logs").glob("*.log")))
            from filibuster.review import write_review

            review = write_review(runs, "fixture").read_text()
            self.assertIn("작업 7/7 완료", review)
            self.assertIn("문항·시드별 대응 근거 12건", review)
            self.assertTrue((runs / "fixture" / "review_pairs.csv").is_file())
            online = {}
            for job in planned_jobs(plan):
                folder = runs / "fixture" / "jobs" / job["job_id"]
                if job["mode"] == "debate":
                    rows = load_jsonl(folder / "raw/agent_responses.jsonl")
                    self.assertEqual(len(rows), 18)
                    online[job["context"]] = {(row["item_id"], row["agent"]): row["raw"] for row in rows if row["round"] == 0}
                    step_0 = next(row for row in rows if row["round"] == 0 and row["agent"] == 0)
                    self.assertIn("museum opens", step_0["raw"])
                    self.assertNotIn("library is unavailable", step_0["raw"])
                    interventions = load_jsonl(folder / "interventions/forks.jsonl")
                    self.assertEqual(len(interventions), 24)
                    self.assertTrue(any(row["action"] == "oracle_replay" for row in interventions))
                    rounds = load_jsonl(folder / "metrics/rounds.jsonl")
                    continued = next(row for row in interventions if row["action"] == "continue" and row["round"] == 1)
                    next_round = next(row for row in rounds if row["item_id"] == continued["item_id"] and row["round"] == 2)
                    self.assertEqual(continued["metrics"]["answer"], next_round["answer"])
                    self.assertEqual(continued["metrics"]["cached_calls"], 3)
                elif job["mode"] == "offline":
                    transitions = load_jsonl(folder / "information/transitions.jsonl")
                    self.assertEqual(sum(row["scope"] == "group" for row in transitions), 6)
                    self.assertTrue(all(row["mode"] == "offline" for row in transitions))
                else:
                    baselines = load_jsonl(folder / "metrics/baselines.jsonl")
                    self.assertEqual(len(baselines), 18)
            self.assertEqual(online["full_history"], online["sliding_window"])
            self.assertEqual(online["full_history"], online["recursive_summary"])
            if all(importlib.util.find_spec(name) for name in ("matplotlib", "pandas", "pyarrow", "scipy")):
                from filibuster.analysis import analyze

                result = analyze(runs / "fixture")
                self.assertEqual(result["records"]["rounds"], 18)
                self.assertEqual(result["records"]["interventions"], 72)
                self.assertEqual(result["coverage"], {"scope": "complete", "jobs": {"complete": 7}})
                self.assertTrue((runs / "fixture" / "analysis/paired_tests.parquet").is_file())

    def test_round_resume_preserves_checkpoint(self):
        from filibuster.backend import make_backend
        from filibuster.engine import Experiment
        from filibuster.store import CachedBackend

        job = planned_jobs(merge(DEFAULTS, {
            "experiment": "resume", "models": ["qwen35_9b"], "datasets": ["hiddenbench"], "contexts": ["full_history"],
            "seeds": [42], "debate": {"max_rounds": 2}, "resources": {"backend": "mock"},
        }))[0]
        sample = assign_agents(Sample(
            "item", "hiddenbench", "Where do we meet?", ["Museum"],
            [Evidence("h1", "The museum opens at eight.", 0)], {"choices": ["Museum", "Park", "Library"]},
        ), 3)
        runtime = job["resources"]
        backend = make_backend("qwen35_9b", {}, runtime)
        with TemporaryDirectory(prefix="filibuster-resume-") as temporary:
            root = Path(temporary)
            cached = CachedBackend(backend, root / "cache.sqlite", "fixture", 16, runtime)
            store = RunStore(root)
            counter = iter([False, True])
            experiment = Experiment(job, [sample], cached, store, lambda: next(counter))
            self.assertFalse(experiment.debate())
            first = store.read("debate", "item", 0)
            self.assertTrue(first)
            self.assertIsNone(store.read("debate", "item", 1))
            experiment.stopping = lambda: False
            self.assertTrue(experiment.debate())
            self.assertEqual(first, store.read("debate", "item", 0))
            self.assertEqual(backend.stats()["model_calls"], 9)
            store.close()
            cached.close()

    def test_recall_probe_has_independent_output_budget(self):
        from filibuster.backend import make_backend
        from filibuster.engine import Experiment
        from filibuster.schema import Generation, Turn
        from filibuster.store import CachedBackend

        job = planned_jobs(merge(DEFAULTS, {
            "experiment": "probe", "models": ["qwen35_9b"], "datasets": ["proofwriter"], "contexts": ["full_history"],
            "seeds": [42], "debate": {"max_rounds": 0, "num_agents": 1},
            "generation": {"max_new_tokens": 192}, "information": {"probe_rounds": [0], "probe_max_tokens": 512},
            "resources": {"backend": "mock", "max_model_len": 2048},
        }))[0]
        fact = "Paul owns a green hat."
        sample = Sample("item", "proofwriter", "Who is taller?", ["Paul"], [Evidence("f1", fact)])
        runtime = job["resources"]
        backend = make_backend("qwen35_9b", {}, runtime)
        with TemporaryDirectory(prefix="filibuster-probe-") as temporary:
            root = Path(temporary)
            cached = CachedBackend(backend, root / "cache.sqlite", "probe", 16, runtime)
            store = RunStore(root)
            store.write("debate", 0, {"item": {"turns": [asdict(Turn(0, 0, "Paul", reasoning=fact))], "memory": {}, "metrics": {}}})
            experiment = Experiment(job, [sample], cached, store, lambda: False)
            with patch.object(cached, "generate", return_value=[Generation('{"recalled":[]}', 20, 4, "stop")]) as generate:
                self.assertTrue(experiment.observe(store))
                request = generate.call_args.args[0][0]
                self.assertEqual(request.max_tokens, 512)
            probe = store.read("information", "item", 0)["probes"][0]
            self.assertEqual(probe["probe_status"], "valid")
            self.assertEqual(probe["recall_rate"], 0)
            store.close()
            cached.close()


if __name__ == "__main__":
    unittest.main()
