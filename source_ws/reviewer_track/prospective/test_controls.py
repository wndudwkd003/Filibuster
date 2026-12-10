import json
import unittest
from pathlib import Path
from reviewer_track.prospective.controls import access_arms, cue_arms, prompt
from reviewer_track.prospective.prepare_panel import excluded_groups


class ControlsTest(unittest.TestCase):
    def setUp(self):
        self.case={"question":"Statement: Ada is quiet.","answer":"true",
                   "background":"[n0] Ada is kind.","target":"[n1] Kind people are quiet.",
                   "distractor":"[n2] Blue people are young."}

    def test_access_and_replay_counts(self):
        arms=list(access_arms(self.case))
        self.assertEqual(len(arms),6)
        for arm in arms:
            present,replay=arm["arm"].split("_")
            self.assertEqual(prompt(arm).count(self.case["target"]),int(present=="present")+int(replay=="target"))
            self.assertEqual(prompt(arm).count(self.case["distractor"]),1+int(replay=="distractor"))
            self.assertNotIn(arm["arm"],prompt(arm))

    def test_cue_and_instruction(self):
        arms=list(cue_arms(self.case))
        self.assertEqual(len(arms),6)
        for arm in arms:
            cue,instruction=arm["arm"].split("_")
            self.assertEqual(prompt(arm).count(self.case["target"]),1)
            if cue!="none":
                self.assertEqual(arm["fields"]["hypothetical_prior_suggestion"],"True" if cue=="correct" else "False")
            self.assertNotIn(arm["arm"],prompt(arm))

    def test_frozen_panel(self):
        root=Path("runs/consolidated_20261207/prospective_panel")
        dev=[json.loads(x) for x in (root/"dev.jsonl").read_text().splitlines()]
        confirm=[json.loads(x) for x in (root/"confirmation.jsonl").read_text().splitlines()]
        self.assertEqual((len(dev),len(confirm)),(20,100))
        groups={c["theory_group"] for c in dev+confirm}
        self.assertEqual(len(groups),120)
        self.assertFalse(groups & excluded_groups(Path("data_expanded")))
        for c in dev+confirm:
            self.assertNotIn(c["target"],c["background"])
            self.assertNotIn(c["distractor"],c["background"])
            self.assertNotEqual(c["target"],c["distractor"])


if __name__=="__main__":
    unittest.main()
