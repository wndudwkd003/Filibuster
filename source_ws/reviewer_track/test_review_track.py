import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from filibuster.backend import make_backend
from filibuster.config import DEFAULTS, merge, planned_jobs, read_plan
from filibuster.contexts import make_context
from filibuster.review_experiment import FACTOR_ARMS, ROUTING_ARMS, ReviewerExperiment, factor_requests, route_action, routed
from filibuster.schema import Evidence, Sample, Turn
from filibuster.store import CachedBackend, RunStore


class ReviewTrackTest(unittest.TestCase):
    def setUp(self):
        self.job=merge(DEFAULTS,{"dataset":"hiddenbench","model":"phi4_mini","context":"full_history",
            "split":"pilot","seed":42,"experiment":"unit","job_id":"id","variant":"default","stage":"unit","mode":"debate",
            "debate":{"max_rounds":2,"num_agents":3,"checkpoints":[0,1,2]},
            "context_settings":{"budget":1024,"full_budget":2048,"history_tokens":24},
            "generation":{"max_new_tokens":200},
            "information":{"datasets":[],"probe_rounds":[]},"interventions":{"actions":[],"rounds":[2]},
            "resources":{"backend":"mock","max_model_len":4096,"request_batch":4},"review_chunk":1})
        self.backend=make_backend("phi4_mini",{},self.job["resources"])
        self.source=Evidence("s1","The cedar bridge carries heavy trucks throughout winter.",0,True)
        self.private=Evidence("s2","The western tunnel is closed for repairs.",2,True)
        self.sample=Sample("a","hiddenbench","Which route is safe? A or B?",["A"],[self.source,self.private])
        self.history=[
            [Turn(0,0,"B",evidence=[f"[s1] {self.source.text}"]),Turn(1,0,"B"),Turn(2,0,"B")],
            [Turn(agent,1,"B",reasoning="Later public discussion about options and uncertainty." * 3) for agent in range(3)],
        ]
        self.window=make_context("sliding_window",self.job["context_settings"],self.backend)

    def test_factorial_keeps_same_missing_claim_and_masks_prior_choices(self):
        requests,audit=factor_requests(self.sample,self.history,self.job,self.backend,self.window)
        self.assertEqual(len(requests),24)
        for agent in (1,2):
            absent=audit["absent_restore_shown",agent]
            present=audit["present_restore_shown",agent]
            self.assertEqual(absent["candidate"]["id"],present["candidate"]["id"])
            self.assertTrue(absent["same_candidate"])
            self.assertTrue(present["preincluded"])
            self.assertNotIn(self.source.text,absent["background_text"])
            self.assertIn(self.source.text,present["background_text"])
            self.assertNotIn("Speaker 1: B",requests["absent_restore_masked",agent].prompt)
            self.assertIn("Speaker 1: B",requests["absent_restore_shown",agent].prompt)
            self.assertNotIn(self.private.text,requests["absent_restore_shown",1].prompt)
            self.assertEqual(len({self.backend.count(requests[arm,agent]) for arm in FACTOR_ARMS}),1)

    def test_policy_decision_does_not_read_answers_or_undisclosed_material(self):
        first=route_action(self.history,self.sample,self.backend,self.window,self.job)
        changed=replace(self.sample,answers=["C"],evidence=[self.source,replace(self.private,text="Completely different hidden facts")])
        second=route_action(self.history,changed,self.backend,self.window,self.job)
        self.assertEqual(first,second)

    def test_partitioned_debate_and_both_forks_persist_all_items(self):
        samples=[self.sample,replace(self.sample,id="b")]
        with tempfile.TemporaryDirectory() as temp, closing(CachedBackend(
                self.backend,Path(temp)/"cache.sqlite","test",4,self.job["resources"])) as cached:
            with closing(RunStore(Path(temp)/"source")) as source:
                e=ReviewerExperiment(self.job,samples,cached,source,lambda:False)
                self.assertTrue(e.debate())
                self.assertEqual(len(source.steps("debate",2)),2)
                for kind,arms in (("factorial",FACTOR_ARMS),("routing",ROUTING_ARMS)):
                    job=merge(self.job,{"mode":"interventions","review":{"kind":kind,"horizon":3},
                                       "interventions":{"actions":list(arms),"rounds":[2]}})
                    with closing(RunStore(Path(temp)/kind)) as store:
                        trial=ReviewerExperiment(job,samples,cached,store,lambda:False)
                        self.assertTrue(trial.branch(source))
                        self.assertTrue(trial.branch(source))
                        records=store.steps("branches",2)
                        self.assertEqual(len(records),2)
                        for result in records.values():
                            self.assertEqual(set(result),set(arms))
                            if kind=="routing":
                                self.assertEqual({v["metrics"]["model_calls"] for k,v in result.items() if k!="stop"},{9})
                                self.assertEqual(result["stop"]["metrics"]["model_calls"],0)
                                self.assertTrue(all(v["intervention"][0]["action"] for k,v in result.items() if k!="stop"))
                        trial.export()
                        self.assertTrue((store.path/"metrics/interventions.jsonl").exists())

    def test_frozen_plans_have_sources_and_five_main_seeds(self):
        for filename in ("plan.yaml","smoke_plan.yaml"):
            plan=read_plan(Path(filename))
            jobs=planned_jobs(plan)
            ids={job["job_id"] for job in jobs}
            self.assertTrue(jobs)
            self.assertTrue(all(job["resources"]["available_gpus"]==[0,1] for job in jobs))
            self.assertTrue(all(job.get("source_job") in ids for job in jobs if job["mode"]!="debate"))
            if filename=="plan.yaml":
                self.assertEqual({job["seed"] for job in jobs},{42,43,44,45,46})
                self.assertEqual(sum(job.get("review",{}).get("kind")=="factorial" for job in jobs),40)


if __name__=="__main__":
    unittest.main()
