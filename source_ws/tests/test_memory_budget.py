import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("pandas") and find_spec("scipy") and find_spec("matplotlib"), "optional analysis stack")
class MemoryBudgetTest(unittest.TestCase):
    def test_matches_last_feasible_round_on_same_item_and_seed(self):
        import pandas as pd

        from filibuster.analysis import memory_budget_comparisons

        common = {"model": "phi", "dataset": "proofwriter", "split": "main", "seed": 42}
        rows = []
        for item, budget in (("a", 4.0), ("b", 7.0)):
            for variant, context, step, seconds, correct in (
                ("default", "sliding_window", 4, budget, False),
                ("lora_raw", "adapter_only", 1, 1.0, False),
                ("lora_raw", "adapter_only", 2, 3.0, True),
                ("lora_raw", "adapter_only", 3, 6.0, False),
            ):
                rows.append({**common, "item_id": item, "variant": variant, "context": context,
                             "round": step, "cumulative_online_call_seconds": seconds, "executed_correct": correct})
        result, = memory_budget_comparisons(pd.DataFrame(rows), {
            "memory_cost_reference_contexts": ["sliding_window"], "primary_rounds": [4], "seeds": [42],
        })
        self.assertEqual(result["mean_candidate_round"], 2.5)
        self.assertEqual(result["mean_candidate_seconds"], 4.5)
        self.assertEqual(result["effect"], .5)
