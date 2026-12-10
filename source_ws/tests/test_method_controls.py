import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from filibuster.backend import MockBackend
from filibuster.contexts import SlidingWindow
from filibuster.interventions import fork_requests, ranked_evidence, replay_pair
from filibuster.prompts import ACTIONS, make_request, with_history
from filibuster.schema import Evidence, Sample, Turn


class ContextSensitiveBackend(MockBackend):
    def count(self, request):
        extra = 7 if "Catalog labels" in request.prompt and "The gate was unlocked" in request.prompt else 0
        return super().count(request) + extra


class InterventionControlsTest(unittest.TestCase):
    def setUp(self):
        self.backend = ContextSensitiveBackend({}, {"max_model_len": 1024})
        self.context = SlidingWindow({}, self.backend)
        self.sample = Sample("sample", "hiddenbench", "Which destination is reachable?", ["East Gate"])
        self.history = [
            [Turn(0, 0, "West Gate", reasoning="The gate was unlocked." * 8,
                  evidence=["The gate was unlocked."])],
            [Turn(0, 1, "East Gate", evidence=["Our choice is East Gate because the road is open."])],
        ]
        self.job = {
            "seed": 42,
            "debate": {"num_agents": 1},
            "generation": {"max_new_tokens": 80, "temperature": 0.7, "top_p": 0.95},
            "interventions": {"actions": ["continue", "practical_replay", "placebo_replay", "independent"],
                              "evidence_tokens": 80},
        }

    def test_placebo_and_real_use_same_rendered_memory(self):
        real = "- The road is open."
        ordinary = make_request(self.sample, 0, 2, self.job, instruction=ACTIONS["practical_replay"], injection=real)
        full = self.context.render({}, self.history, ordinary, 900)
        self.assertEqual(full.turn_ids, ["0:0", "1:0"])
        requests, views, _ = replay_pair(
            self.sample, 0, 2, real, self.job, self.context, self.backend, {}, self.history, full.extra["input_tokens"],
        )
        practical, placebo = views["practical_replay"], views["placebo_replay"]
        self.assertEqual(practical.text, placebo.text)
        self.assertEqual(practical.turn_ids, ["1:0"])
        self.assertEqual(practical.extra["background_id"], placebo.extra["background_id"])
        for action, view in views.items():
            self.assertEqual(self.backend.count(with_history(requests[action], view.text)), view.extra["input_tokens"])
            self.assertFalse(view.extra["over_budget"])

    def test_independent_reuses_content_without_votes_or_attribution(self):
        requests = {
            action: (request, metadata)
            for action, _, request, metadata in fork_requests(
                self.sample, self.history, {}, self.job, self.context, self.backend, 800,
            )
        }
        independent, metadata = requests["independent"]
        self.assertEqual(metadata["injection"], requests["practical_replay"][1]["injection"])
        self.assertEqual(metadata["injection_tokens"], requests["placebo_replay"][1]["injection_tokens"])
        self.assertIn("the road is open", independent.prompt)
        self.assertNotIn("Our choice", independent.prompt)
        self.assertNotIn("West Gate", independent.prompt)
        self.assertNotIn("Agent 1", independent.prompt)
        self.assertEqual(len({request.seed for request, _ in requests.values()}), 1)

    def test_replay_requires_public_claim_content_and_deduplicates_citation_styles(self):
        sample = Sample("hidden", "hiddenbench", "Which gate is reachable?", ["East Gate"], [
            Evidence("doc:2", "The road is open.", owner=0),
        ])
        history = [[Turn(0, 0, "East Gate", evidence=["doc:2", "The road is open. (doc:2)", "[doc:2] The road is open."])]]
        ranked = ranked_evidence(sample, history, [])
        self.assertEqual(len(ranked), 1)
        self.assertIn("The road is open", ranked[0][0])


@unittest.skipUnless(
    importlib.util.find_spec("pandas") and importlib.util.find_spec("scipy"), "analysis dependencies unavailable",
)
class PairedAnalysisControlsTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "figure dependency unavailable")
    def test_main_and_full_panels_get_separate_figures(self):
        import pandas as pd

        from filibuster.figures import generate_figures

        rounds = pd.DataFrame([
            {"split": "main", "variant": "default", "dataset": "proofwriter"},
            {"split": "full", "variant": "default", "dataset": "hiddenbench"},
            {"split": "full", "variant": "default", "dataset": "math500"},
        ])
        with TemporaryDirectory() as temporary, patch("filibuster.figures._render_split") as render:
            directory = Path(temporary)
            generate_figures(directory, rounds, pd.DataFrame(), rounds, {})
            panels = {args[0]: (list(args[1]["dataset"]), list(args[3]["dataset"])) for args, _ in render.call_args_list}
            self.assertEqual(panels[directory], (["proofwriter"], ["proofwriter"]))
            self.assertEqual(panels[directory / "full"], (["hiddenbench", "math500"], ["hiddenbench", "math500"]))

    def test_failed_generation_is_censored_and_standard_mad_is_matched_by_seed(self):
        import pandas as pd

        from filibuster.statistics import round_comparisons

        cases = []
        for item in ("a", "b", "c"):
            for seed in (42, 43):
                labels = {
                    "model": "qwen35_9b", "dataset": "proofwriter", "split": "main", "context": "full_history",
                    "item_id": item, "seed": seed,
                }
                cases.extend([
                    {**labels, "variant": "standard_mad_2", "round": 2, "correct": False, "overflow_calls": 0},
                    {**labels, "variant": "default", "round": 4, "correct": True,
                     "overflow_calls": int(item == "c" and seed == 43)},
                ])
        tests = round_comparisons(pd.DataFrame(cases), pd.DataFrame(), {
            "seeds": [42, 43], "primary_rounds": [4], "bootstrap": 100,
        })
        effects = [test for test in tests if test["family"] == "standard_mad"]
        self.assertEqual(len(effects), 1)
        result = effects[0]
        self.assertEqual(result["reference_round"], 2)
        self.assertEqual(result["candidate_failed_item_seeds"], 1)
        self.assertEqual(result["paired_items"], 2)
        self.assertEqual(result["effect"], 1.0)
