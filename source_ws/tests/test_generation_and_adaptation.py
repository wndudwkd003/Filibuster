import unittest
from dataclasses import replace

from filibuster.adaptation import raw_training_target, selective_training_target, training_text
from filibuster.backend import MockBackend
from filibuster.contexts import FullHistory, SlidingWindow, audit_history, audit_view
from filibuster.prompts import make_request
from filibuster.schema import Evidence, Generation, Sample, Turn, parse_job_turn
from filibuster.selective_evidence import selective_claims


class GenerationAndAdaptationTests(unittest.TestCase):
    def test_raw_budget_covers_each_speaker_in_the_latest_round(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return text.split()

        history = [[Turn(0, 0, "old")], [Turn(agent, 1, f"new{agent}", reasoning="long " * 20) for agent in range(3)]]
        tokens, provenance = raw_training_target(Tokenizer(), history, 2, 18)
        self.assertEqual(provenance, ["1:0", "1:1", "1:2"])
        self.assertEqual(len(tokens), 18)
        self.assertTrue({"new0", "new1", "new2"}.issubset(tokens))

    def test_answer_recovery_is_explicit_and_evidence_is_not_invented(self):
        generation = Generation('{"answer":"B","evidence":["Truncated', 30, 64, "length")
        plain = parse_job_turn({"generation": {}}, 0, 0, generation)
        recovered = parse_job_turn({"generation": {"answer_policy": "first_field_on_length"}}, 0, 0, generation)
        self.assertEqual(plain.answer, "")
        self.assertEqual(recovered.answer, "B")
        self.assertEqual(recovered.raw, generation.text)
        self.assertIs(recovered.parsed, False)
        self.assertEqual(recovered.evidence, [])
        self.assertEqual(recovered.extras["answer_extraction"], "truncated_first_field")

    def test_structured_debate_requires_a_complete_object_and_leaves_other_tasks_free(self):
        job = {"seed": 42, "generation": {
            "max_new_tokens": 512, "temperature": .7, "top_p": .95,
            "response_profile": "compact", "structured_json": True,
        }}
        sample = Sample("test", "proofwriter", "Is it red?", ["true"])
        answer = make_request(sample, 0, 0, job)
        probe = make_request(sample, 0, 2, job, response='Return {"recalled": []}.')
        self.assertTrue(answer.structured_json)
        self.assertFalse(probe.structured_json)
        value = '{"answer":"true","reasoning":"It is red.","evidence":[]}'
        good = parse_job_turn(job, 0, 0, Generation(value, 32, 24, "stop"))
        extra = parse_job_turn(job, 0, 0, Generation(value + ' more text', 32, 26, "stop"))
        self.assertTrue(good.parsed)
        self.assertFalse(extra.parsed)

    def test_selective_only_uses_newly_learnable_visible_evidence(self):
        sample = Sample("test", "hiddenbench", "Which door is safe?", ["Gold label"],
                        [Evidence("f1", "The left door is safe."),
                         Evidence("f2", "The right door is unsafe.", 1)])
        history = [
            [Turn(0, 0, "A", evidence=["The left door is safe (f1)"])],
            [Turn(1, 1, "B", evidence=["[f1] The left door is safe", "[f2] The right door is unsafe"])],
        ]
        text, qty, keys = training_text("selective", sample, 0, history, 2, 8)
        self.assertEqual((qty, keys), (2, ["f1", "f2"]))
        self.assertEqual(text, "[f1] The left door is safe.\n[f2] The right door is unsafe.")
        self.assertEqual(training_text("selective", sample, 0, history, 2, 8, keys), ("", 0, []))

    def test_selective_resolves_bare_ids_to_visible_source_text(self):
        sample = Sample("test", "proofwriter", "Which door is safe?", ["gold"],
                        [Evidence("triple8", "The left door is safe."),
                         Evidence("triple9", "The right door is closed.", 1)])
        history = [[Turn(0, 1, "gold", evidence=["TRIPLE8", "[triple9]", "[triple8] The left door is unsafe."])]]
        text, count, ids = training_text("selective", sample, 0, history, 1, 8)
        self.assertEqual((text, count, ids), ("[triple8] The left door is safe.", 1, ["triple8"]))

    def test_private_notes_require_owner_content_and_preserve_only_observed_fragments(self):
        sample = Sample("audit", "hiddenbench", "Is the gate open?", ["B"], [
            Evidence("secret", "The gate is open. The west road is flooded.", owner=1),
        ])
        start = [
            [Turn(0, 0, "A", evidence=["[secret] The gate is open."]), Turn(1, 0, "B", evidence=["[secret]"])],
            [Turn(1, 1, "B", evidence=["[secret] The gate is [not] open.", "The gate is open? [secret]"])],
        ]
        self.assertEqual(selective_claims(sample, 0, start, 4, 8), [])
        history = start + [
            [Turn(1, 2, "B", reasoning='["secret","The gate is open."]')],
            [Turn(0, 3, "A", evidence=["[secret]", "The gate is open.", "The west road is flooded."])],
        ]
        claims = selective_claims(sample, 0, history, 1, 8)
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].text, "The gate is open.")
        self.assertEqual(claims[0].disclosure_turn_id, "2:1")
        self.assertEqual(claims[0].turn_id, "3:0")
        self.assertEqual(selective_claims(sample, 0, history, 1, 8, [claims[0].id]), [])

    def test_proofwriter_rule_chaining_preserves_live_premises_and_ignores_gold_metadata(self):
        sample = Sample("proof-audit", "proofwriter", "Is the bear rough?", ["true"], [
            Evidence("triple1", "The bear is blue.", owner=1),
            Evidence("rule1", "Blue things are white."),
            Evidence("rule2", "If something is white then it is rough."),
        ], metadata={"propositions": [
            {"id": "gold", "status": "valid", "text": "The bear is quiet.", "source_ids": ["triple1"]},
        ]})
        pre = [[Turn(0, 0, "True", evidence=["The bear is rough.", "The bear is quiet."])]]
        share = [Turn(1, 1, "True", evidence=["[triple1] The bear is blue."])]
        self.assertFalse(any(claim.kind == "derived" for claim in selective_claims(sample, 0, pre + [share], 4, 8)))
        end = [Turn(0, 2, "True", evidence=["The bear is rough.", "Bear is rough.", "The bear is quiet."])]
        claims = selective_claims(sample, 0, pre + [share, end], 1, 8)
        self.assertEqual([claim.text for claim in claims], ["The bear is rough."])
        claim = claims[0]
        self.assertEqual(claim.kind, "derived")
        self.assertEqual(claim.source_ids, ("rule1", "rule2", "triple1"))
        self.assertTrue(claim.parent_ids[0].startswith("proof:"))
        self.assertIn("[rule2]", claim.target())
        self.assertEqual(selective_claims(sample, 0, pre + [share, end], 1, 8, [claim.id]), [])

        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return text.split()

        history = pre + [share, end]
        self.assertEqual(selective_training_target(Tokenizer(), sample, 0, history, 1, 5, 8, ()), ([], []))
        tokens, retained = selective_training_target(Tokenizer(), sample, 0, history, 1, 20, 8, ())
        self.assertEqual(tokens, claim.target().split())
        self.assertEqual(retained, [claim])

    def test_closed_world_derivation_requires_a_complete_theory_and_records_absence(self):
        sample = Sample("closed", "proofwriter", "Use closed-world reasoning. Is Erin rough?", [], [
            Evidence("triple1", "Erin is blue."),
            Evidence("rule1", "If someone is blue and not kind then they are rough."),
        ])
        history = [[Turn(0, 0, "true", evidence=["Erin is rough.", "Erin is not kind."])]]
        claims = selective_claims(sample, 0, history, 1, 8)
        self.assertEqual([claim.text for claim in claims], ["Erin is rough."])
        self.assertEqual(claims[0].source_ids, ("rule1", "triple1"))
        self.assertEqual(claims[0].absence_assumptions, (("erin", "is", "kind"),))
        self.assertIn("Absent under the closed-world assumption", claims[0].target())
        self.assertEqual(selective_claims(replace(sample, question="Use open-world reasoning."), 0, history, 1, 8), [])

        hidden = replace(sample, evidence=[*sample.evidence, Evidence("triple2", "Erin is young.", owner=1)])
        self.assertEqual(selective_claims(hidden, 0, history, 1, 8), [])

        positive = replace(sample, evidence=[*sample.evidence, Evidence("rule2", "Blue people are kind.")])
        self.assertEqual(selective_claims(positive, 0, history, 1, 8), [])

    def test_window_audit_exposes_removed_turn_and_citation(self):
        backend = MockBackend({}, {})
        window = SlidingWindow({}, backend)
        sample = Sample("test", "proofwriter", "Is the blue door open?", ["true"])
        request = make_request(sample, 0, 2, {"seed": 42, "generation": {
            "max_new_tokens": 128, "temperature": .7, "top_p": .95,
        }})
        history = [[Turn(0, 0, "true", reasoning="old context " * 128, evidence=["old (f1)"])],
                   [Turn(0, 1, "true", evidence=["f2"])]]
        view = window.render({}, history, request, backend.count(request) + 128)
        record = audit_view(view, audit_history(backend, history, {"f1", "f2"}), {"f1", "f2"})
        self.assertEqual(record["omitted_turn_ids"], ["0:0"])
        self.assertEqual(record["active_reference_ids"], ["f2"])
        self.assertEqual(record["archived_source_ids"], ["f1", "f2"])
        self.assertTrue(record["compression_active"])

    def test_history_budget_preserves_task_prompt_and_full_history_reference(self):
        backend = MockBackend({}, {})
        sample = Sample("test", "proofwriter", "What is true?", ["true"], public_context="material " * 1024)
        job = {"seed": 42, "generation": {"max_new_tokens": 128, "temperature": .7, "top_p": .95}}
        request = make_request(sample, 0, 2, job)
        history = [[Turn(0, 0, "true", reasoning="old context " * 450)]]
        settings = {"history_tokens": 128}
        bounded = SlidingWindow(settings, backend).render({}, history, request, 4096)
        full = FullHistory(settings, backend).render({}, history, request, 4096)
        self.assertFalse(bounded.extra["over_budget"])
        self.assertEqual(bounded.turn_ids, [])
        self.assertGreater(bounded.extra["input_budget"], 1024)
        self.assertEqual(full.turn_ids, ["0:0"])


if __name__ == "__main__":
    unittest.main()
