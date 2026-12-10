import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

HAS_PANDAS = importlib.util.find_spec("pandas") is not None
if HAS_PANDAS:
    import pandas as pd

    from filibuster.followup_evidence import KEYS, lagged_recovery, summarize_evidence, trajectory_pairs, transition_stats


def record(item, round_index, outcome, seed=42, parsed=3):
    key = ("proofwriter", "pilot", "phi4_mini", "sliding_window", "default", item, str(seed))
    return {
        **dict(zip(KEYS, key)), "mode": "debate", "round": round_index,
        "executed_correct": outcome, "n_agents": 3, "parsed_answers": parsed, "valid_answers": parsed,
    }


@unittest.skipUnless(HAS_PANDAS, "analysis dependencies unavailable")
class PilotEvidenceTest(unittest.TestCase):
    def test_transition_averages_seeds_inside_items_and_retains_format_sensitivity(self):
        rows = pd.DataFrame([
            record("00", 0, 0), record("00", 16, 1),
            record("00", 0, 0, seed=43), record("00", 16, 1, seed=43),
            record("01", 0, 1), record("01", 16, 0, parsed=2),
        ])
        pair, _ = trajectory_pairs(rows, 16)
        stats = transition_stats(pair)
        self.assertEqual(stats["matched_round_items"], 2)
        self.assertEqual(stats["gain"], 0)
        self.assertEqual(stats["format_clean_matched_items"], 1)
        self.assertEqual(stats["strict_gain"], 1)

    def test_lagged_recovery_requires_adjacent_valid_rounds(self):
        rows = []
        gain = []
        for item in ("00", "01"):
            points = [(1, 0, 1), (2, 1, 0), (3, 0, 0), (4, 0, 0)]
            for step, outcome, exposure in points:
                values = record(item, step, outcome)
                rows.append(values)
                gain.append({**values, "verified_relevant_gain": exposure})
        # Non-adjacent history and a malformed response are outside the event sample.
        rows += [record("02", 1, 0), record("02", 3, 1), record("03", 1, 0), record("03", 2, 1, parsed=0)]
        gain += [{**record(item, 1, 0), "verified_relevant_gain": 1} for item in ("02", "03")]
        _, trajectories = trajectory_pairs(pd.DataFrame(rows), 16)
        results, diagnostic = lagged_recovery(trajectories, pd.DataFrame(gain), 16)
        self.assertEqual(diagnostic, "")
        self.assertEqual(len(results), 1)
        row = results[0]
        self.assertEqual((row["gain_items"], row["no_gain_items"], row["items_in_both"]), (2, 2, 2))
        self.assertEqual(row["same_item_difference"], 1)

    def test_review_waits_for_complete_analysis(self):
        with TemporaryDirectory() as scratch:
            run = Path(scratch)
            directory = run / "analysis"
            directory.mkdir()
            (directory / "manifest.json").write_text(json.dumps({"coverage": {"scope": "interim"}}))
            report = summarize_evidence(run)
            self.assertFalse(report["ready"])
            self.assertFalse((run / report["paths"]["markdown"]).exists())


if __name__ == "__main__":
    unittest.main()
