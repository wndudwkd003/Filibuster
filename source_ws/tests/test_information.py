import importlib.util
import unittest

from filibuster.evaluation import musique_support_score
from filibuster.information import InformationTracker, parse_probe
from filibuster.schema import Evidence, Sample, Turn


class InformationTrackerTest(unittest.TestCase):
    def test_question_mentions_are_excluded_from_retention(self):
        given_fact = "Mary has a blue shirt."
        sample = Sample(
            "question", "proofwriter", "Statement: Mary is tall.", ["true"],
            evidence=[Evidence("e1", given_fact)],
            metadata={"propositions": [{
                "id": "p1", "text": "Mary is tall.", "status": "valid",
            }]},
        )
        tracker = InformationTracker(sample)
        turns = [Turn(0, 0, "True", reasoning=f"Therefore, Mary is tall. {given_fact}")]
        _, states = tracker.observe(0, turns, {0: sample.question})
        group = states[-1]
        self.assertEqual(group["gain"], 2)
        self.assertEqual(group["present_valid"], 0)
        self.assertEqual(tracker.score_probe(0, 0, [given_fact])["recall_rate_absent"], 1.0)
        self.assertEqual(tracker.score_probe(0, 0, ["Mary is tall."])["recalled_count"], 0)
        self.assertEqual(tracker.score_probe(0, 0, ["Mary is tall."])["query_mentions_excluded"], 1)
        self.assertEqual(tracker.score_probe(0, 0, [f"I cannot recall whether {given_fact}"])["recalled_count"], 0)

    def test_private_sharing_requires_the_fact_in_a_nonowners_input(self):
        fact = "Paul owns a green hat."
        sample = Sample("hidden", "hiddenbench", "Who owns a hat?", ["Paul"], [Evidence("f1", fact, 0)])
        tracker = InformationTracker(sample)
        source_only = [Turn(0, 0, "Paul", evidence=[f"[f1] {fact}"])]
        _, initial = tracker.observe(0, source_only, {0: fact, 1: "[f1] Paul mentioned some evidence."})
        self.assertEqual(initial[-1]["private_shared"], 0)
        _, later = tracker.observe(1, [], {0: fact, 1: fact})
        self.assertEqual(later[-1]["private_shared"], 1)

    def test_parenthesized_citations_attribute_content_and_bare_ids_are_not_facts(self):
        fact = "Paul owns a green hat."
        sample = Sample("hidden", "hiddenbench", "Who owns a hat?", ["Paul"], [
            Evidence("f1", fact, 0), Evidence("doc:2", fact, 1),
        ])
        tracker = InformationTracker(sample)
        records, initial = tracker.observe(0, [Turn(0, 0, "Paul", evidence=[f"{fact} (F1)", "doc:2", "[doc:2]"])], {
            0: f"[f1] {fact}", 1: "Evidence: f1",
        })
        self.assertEqual([(row["verification_status"], row["source_ids"]) for row in records], [("valid", ["f1"])])
        self.assertEqual(initial[-1]["private_shared"], 0)
        self.assertEqual(tracker.score_probe(0, 1, ["f1", "[f1]"])["recalled_count"], 0)
        _, later = tracker.observe(1, [], {0: f"[f1] {fact}", 1: f"{fact} (F1)"})
        self.assertEqual(later[-1]["private_shared"], 1)

    def test_musique_support_accepts_explicit_citation_forms_and_penalizes_invalid_ids(self):
        sample = Sample("question", "musique", "What happened?", ["gold"], [
            Evidence("p1", "One detail.", relevant=True), Evidence("p2", "Another detail.", relevant=True),
        ])
        accepted = musique_support_score(sample, ["A supporting detail (P1).", "p2"])
        self.assertEqual(accepted, {"support_em": 1.0, "support_f1": 1.0})
        invalid = musique_support_score(sample, ["p1: One detail.", "[p2]", "[p99]"])
        self.assertEqual(invalid, {"support_em": 0.0, "support_f1": .8})

    def test_recovery_denominator_counts_previously_accessible_facts(self):
        first = "Paul owns a green hat."
        second = "Mary wears green socks."
        sample = Sample(
            "hidden", "hiddenbench", "Who wears green?", ["Paul"],
            [Evidence("f1", first), Evidence("f2", second)],
        )
        tracker = InformationTracker(sample)
        tracker.observe(0, [Turn(0, 0, "Paul", reasoning=first)], {0: first})
        tracker.observe(1, [], {0: ""})
        _, states = tracker.observe(2, [Turn(0, 2, "Both", reasoning=second)], {0: f"{first}\n{second}"})
        stats = states[-1]
        self.assertEqual(stats["recovered"], 1)
        self.assertEqual(stats["newly_accessible"], 1)
        self.assertEqual(stats["recovery_rate"], 1.0)

    def test_empty_recall_is_measurable_and_failed_probes_are_censored(self):
        fact = "Paul owns a green hat."
        sample = Sample("probe", "proofwriter", "Who is taller?", ["Paul"], [Evidence("f1", fact)])
        tracker = InformationTracker(sample)
        tracker.observe(0, [Turn(0, 0, "Paul", reasoning=fact)], {0: fact})
        candidates = [
            ('{"recalled":[]}', "stop", "valid", 0.0),
            ('{"recalled":[1]}', "stop", "malformed", None),
            ('{"recalled":["Paul', "length", "length", None),
            ('{"recalled":[]}', "length", "length", None),
            ("", "context_overflow", "execution_failed", None),
        ]
        for text, finish, expected_status, expected_rate in candidates:
            with self.subTest(text=text, finish=finish):
                status, recalled = parse_probe(text, finish)
                scored = tracker.score_probe(0, 0, recalled)
                self.assertEqual(status, expected_status)
                self.assertEqual(scored["target_count"], 1)
                self.assertEqual(scored["present_count"], 1)
                self.assertEqual(scored["recall_rate"], expected_rate)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("numpy", "pandas", "scipy")), "analysis dependencies unavailable")
    def test_legacy_probe_results_recover_status_from_generation(self):
        import pandas as pd

        from filibuster.analysis import mark_probe_outcomes

        raw = pd.DataFrame([
            {"recall_rate": 0.0, "generation": {"text": '{"recalled":[]}', "finish_reason": "stop"}},
            {"recall_rate": 0.0, "generation": {"text": '{"recalled":[', "finish_reason": "length"}},
            {"recall_rate": 1.0, "probe_status": "valid"},
        ])
        outcomes = mark_probe_outcomes(raw)
        self.assertEqual(outcomes["probe_status"].tolist(), ["valid", "length", "valid"])
        self.assertEqual(outcomes["probe_scored"].tolist(), [True, False, True])
        self.assertTrue(pd.isna(outcomes.loc[1, "recall_rate"]))
        self.assertEqual(outcomes["recall_rate"].mean(), 0.5)

    def test_identical_facts_require_source_attribution_to_count_as_shared(self):
        fact = "Paul owns a green hat."
        sample = Sample(
            "ambiguous", "hiddenbench", "Who owns a hat?", ["Paul"],
            [Evidence("f1", fact, 0, True), Evidence("f2", fact, 1, False)],
        )
        tracker = InformationTracker(sample)
        records, initial = tracker.observe(0, [
            Turn(0, 0, "Paul", evidence=[f"[f1] {fact}"]),
            Turn(1, 0, "Paul", evidence=[fact]),
        ], {0: f"[f1] {fact}", 1: f"[f2] {fact}"})
        self.assertEqual(initial[-1]["private_shared"], 0)
        self.assertEqual(initial[-1]["relevant_known"], 1)
        self.assertTrue(records[1]["same_round_duplicate"])
        _, later = tracker.observe(1, [], {0: f"[f1] {fact}", 1: f"[f1] {fact}"})
        self.assertEqual(later[-1]["private_shared"], 1)
