from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from filibuster.backend import MockBackend
from filibuster.config import DEFAULTS, merge, planned_jobs
from filibuster.disclosure import TimedDisclosure
from filibuster.engine import Experiment
from filibuster.schema import Evidence, Sample
from filibuster.store import CachedBackend, RunStore


class RecordingBackend(CachedBackend):
    def generate(self, requests, **options):
        self.requests.extend((options.get("phase"), request) for request in requests)
        return super().generate(requests, **options)


class DisclosureTests(unittest.TestCase):
    def setUp(self):
        self.sample = Sample("item", "hiddenbench", "Where do we meet?", ["Museum"], [
            Evidence("private-1", "The museum opens at eight.", 0),
            Evidence("private-2", "The park is closed.", 1),
            Evidence("public", "The town has three meeting halls."),
        ], {"choices": ["Museum", "Park", "Library"]})
        self.job = planned_jobs(merge(DEFAULTS, {
            "experiment": "disclosure-fixture", "models": ["qwen35_9b"], "datasets": ["hiddenbench"],
            "contexts": ["full_history"], "seeds": [42], "debate": {"max_rounds": 8},
            "information": {"probe_rounds": [3]}, "interventions": {"actions": []},
            "resources": {"backend": "mock"}, "disclosure": {"first_round": 4, "release_round": 4},
        }))[0]
        self.backend = MockBackend({}, self.job["resources"])

    def test_schedule_arms_share_target_without_using_gold(self):
        early = TimedDisclosure.prepare(self.sample, self.job, self.backend)
        for release in (8, None):
            job = {**self.job, "disclosure": {"first_round": 4, "release_round": release}}
            altered = replace(self.sample, answers=["Park"], evidence=list(reversed(self.sample.evidence)))
            control = TimedDisclosure.prepare(altered, job, self.backend)
            self.assertEqual((control.source_id, control.owner), (early.source_id, early.owner))
            self.assertEqual(control.exposure(3), ("none", "", 0))
            self.assertEqual(control.exposure(4)[0], "sham")
            self.assertEqual(control.exposure(4)[2], early.exposure(4)[2])
            self.assertNotIn(early.source_id, control.exposure(4)[1])
            self.assertEqual(control.exposure(8)[0], "note" if release else "sham")
            self.assertEqual(control.exposure(8, early.owner), early.exposure(8, early.owner))
        self.assertEqual(early.exposure(4), early.exposure(8))

    def test_debate_and_probe_record_actual_disclosure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with closing(RecordingBackend(self.backend, root / "cache.sqlite", "fixture", 16,
                                          self.job["resources"])) as backend, closing(RunStore(root)) as store:
                backend.requests = []
                experiment = Experiment(self.job, [self.sample], backend, store, lambda: False)
                selected = experiment.disclosures[self.sample.id]
                self.assertTrue(experiment.debate())
                self.assertTrue(experiment.observe(store))
                experiment.export()

                answer_prompts = [request.prompt for phase, request in backend.requests
                                  if phase == "initial" or phase.startswith("debate")]
                arm = f"Excerpts provided for this step:\n{selected.note}"
                self.assertEqual(len(answer_prompts), 27)
                self.assertNotIn("Excerpts provided for this step", answer_prompts[selected.owner])
                self.assertIn(selected.note, answer_prompts[selected.owner])
                self.assertNotIn(arm, answer_prompts[9])
                recipient_ids = sorted(set(range(3)) - {selected.owner})
                for agent in recipient_ids:
                    self.assertIn(arm, answer_prompts[12 + agent])
                own_prompt = answer_prompts[12 + selected.owner]
                self.assertNotIn(arm, own_prompt)
                self.assertIn(selected.note, own_prompt)
                self.assertIn(f"Excerpts provided for this step:\n{selected.sham}", own_prompt)
                probes = [request.prompt for phase, request in backend.requests if phase == "probe"]
                self.assertEqual([agent for agent, prompt in enumerate(probes) if arm in prompt], recipient_ids)
                rows = [json.loads(row) for row in (root / "contexts/disclosure.jsonl").read_text().splitlines()]
                self.assertEqual(rows[3]["exposure"], "none")
                self.assertEqual(rows[4]["exposed_agents"], [0, 1, 2])
                self.assertEqual(rows[4]["note_recipient_agents"], recipient_ids)
                self.assertEqual(rows[4]["sham_recipient_agents"], [selected.owner])
                self.assertEqual(rows[4]["injection_tokens"], selected.note_tokens)
