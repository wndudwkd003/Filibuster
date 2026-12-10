"""CPU tests of exact training targets, adapter reset contract and resume."""
import json
import re
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from filibuster.backend import MockBackend
from filibuster.data import load_samples,assign_agents
from filibuster.engine import turns_in
from filibuster.contexts import make_context
from filibuster.pulse_runner import read_source
from filibuster.schema import stable_id
from filibuster.store import CachedBackend,RunStore
from filibuster.tta_fixed_runner import build_agent,run_tta_job
from tta_analysis import analyze


class TokenizerFixture:
    def encode(self,text,add_special_tokens=False):
        return list(range(len(re.findall(r"\w+|[^\w\s]",text))))


class BackendFixture(MockBackend):
    def __init__(self,*args):
        super().__init__(*args)
        self.tokenizer=TokenizerFixture()

    def _response(self,request):
        return json.dumps({"answer":"A","reasoning":"Synthetic fixture only.","evidence":[]})


class LearnerFixture:
    def __init__(self,backend,path,settings,model_alias):
        self.settings=settings

    def train_target(self,sample,agent,target):
        return {"steps":self.settings["gradient_steps"] if target else 0,"target_tokens":len(target),"seconds":.01 if target else 0,"losses":[]}

    def select(self,state):
        pass

    def close(self):
        pass


class TTARuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(__file__).resolve().parents[1]
        cls.smoke=cls.root/"queue/filibuster_tta_recovery_smoke"
        cls.data=cls.root.parents[1]/"data_expanded"
        cls.runtime={"max_model_len":32768,"request_batch":1}
        cls.models=json.loads((cls.smoke/"models.json").read_text())
        with closing(sqlite3.connect(cls.root/"queue/queue.sqlite")) as c:
            cls.jobs=[json.loads(row[0]) for row in c.execute("SELECT config FROM jobs WHERE experiment=?",(cls.smoke.name,))]

    def test_training_prompt_matching(self):
        with tempfile.TemporaryDirectory() as temp:
            for job in self.jobs:
                samples=[assign_agents(s,3) for s in load_samples(self.data,"hiddenbench",job["split"])]
                samples=sorted(samples,key=lambda s:stable_id(job["sampling"]["seed"],s.dataset,s.id))[:2]
                records=read_source({**job,"context":"full_history"},samples)
                base=BackendFixture({"alias":job["model"]},self.runtime)
                with closing(CachedBackend(base,Path(temp)/"cache.sqlite",job["model"],1,self.runtime)) as backend:
                    window=make_context("sliding_window",job["context_settings"],backend)
                    for sample in samples:
                        history=[turns_in(records[sample.id][step]) for step in range(17)]
                        for agent in range(3):
                            req,target,audit=build_agent(sample,agent,history,job,backend,window)
                            self.assertEqual(len(target["raw"]),len(target["selective"]))
                            self.assertTrue(audit["matched"])
                            self.assertEqual(req["frozen"],req["raw_tta"])
                            self.assertEqual(req["frozen"],req["selective_tta"])
                            self.assertEqual(len({backend.count(x) for x in req.values()}),1)
                            self.assertEqual(len({x.seed for x in req.values()}),1)

    def test_resume_and_paired_analysis(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            run=root/self.smoke.name;run.mkdir()
            for file in ("manifest.json","config.json"):
                shutil.copy2(self.smoke/file,run/file)
            with sqlite3.connect(root/"queue.sqlite") as c:
                c.execute("CREATE TABLE jobs(id TEXT,status TEXT,config TEXT,experiment TEXT)")
                for i,job in enumerate(self.jobs):
                    base=BackendFixture({"alias":job["model"]},self.runtime)
                    model=self.models[job["model"]]
                    with closing(CachedBackend(base,root/"cache.sqlite",job["model"],1,self.runtime)) as backend:
                        if i==0:
                            checks=iter([False,True])
                            self.assertFalse(run_tta_job(run,self.data,job,backend,self.runtime,model,lambda:next(checks),LearnerFixture))
                            with closing(RunStore(run/"jobs"/job["job_id"])) as store:
                                self.assertEqual(len(store.steps("branches",16)),1)
                        self.assertTrue(run_tta_job(run,self.data,job,backend,self.runtime,model,lambda:False,LearnerFixture))
                    raw=[json.loads(line) for line in (run/"jobs"/job["job_id"]/"metrics/tta.jsonl").read_text().splitlines()]
                    self.assertEqual(len(raw),8)
                    self.assertTrue(all(r["execution_ok"] for r in raw))
                    c.execute("INSERT INTO jobs VALUES(?,?,?,?)",(job["job_id"],"complete",json.dumps(job),run.name))
            report=analyze(run)
            self.assertFalse(report["primary_correction_ready"])
            self.assertEqual(report["matched_cases"],4)
            with sqlite3.connect(root/"queue.sqlite") as c:
                c.execute("UPDATE jobs SET status='pending' WHERE id=?",(self.jobs[0]["job_id"],))
            self.assertFalse(analyze(run)["quality_gate_passed"])


if __name__=="__main__":
    unittest.main()
