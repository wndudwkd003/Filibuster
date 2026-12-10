"""CPU acceptance checks using genuine archived source states with a mock backend."""
import json
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from filibuster.backend import MockBackend
from filibuster.data import load_samples,assign_agents
from filibuster.pulse_runner import pair_requests,read_source,run_pulse_job,select_note
from filibuster.runner import run_job
from filibuster.schema import stable_id
from filibuster.store import CachedBackend,RunStore
from pulse_analysis import analyze


class PulseFixture(MockBackend):
    def _response(self,request):
        return json.dumps({"answer":"A","reasoning":"Synthetic test fixture.","evidence":[]})


class PulseRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(__file__).resolve().parents[1]
        cls.smoke=cls.root/"queue/filibuster_s1_pulse_smoke"
        cls.data=cls.root.parents[1]/"data_expanded"
        with closing(sqlite3.connect(cls.root/"queue/queue.sqlite")) as c:
            cls.jobs=[json.loads(row[0]) for row in c.execute("SELECT config FROM jobs WHERE experiment=?",(cls.smoke.name,))]
        cls.models=json.loads((cls.smoke/"models.json").read_text())
        cls.runtime={"max_model_len":32768,"request_batch":12,"phase_batches":{"interventions_full":12}}

    def samples(self,job):
        s=[assign_agents(x,3) for x in load_samples(self.data,"hiddenbench",job["split"])]
        return sorted(s,key=lambda x:stable_id(job["sampling"]["seed"],x.dataset,x.id))[:job["sample_limit"]]

    def test_same_history_and_owner(self):
        for job in self.jobs:
            samples=self.samples(job)
            records=read_source(job,samples)
            backend=MockBackend({"alias":job["model"]},self.runtime)
            for sample in samples:
                ids=[]
                for step in (4,16):
                    requests,audit=pair_requests(sample,records[sample.id],step,job,backend)
                    ids.append(audit["source_id"])
                    self.assertEqual(len(audit["history_turn_ids"]),3*(step+1))
                    self.assertEqual(len(requests),6)
                    self.assertTrue(audit["matched"])
                    for agent in range(3):
                        a,b=requests["pulse",agent],requests["sham",agent]
                        self.assertEqual(backend.count(a),backend.count(b))
                        self.assertEqual(a.seed,b.seed)
                        self.assertEqual(a.max_tokens,b.max_tokens)
                        if agent==audit["owner"]:
                            self.assertEqual(a,b)
                        else:
                            self.assertNotEqual(a,b)
                    self.assertEqual(audit["source_id"],select_note(sample,job["seed"]).id)
                self.assertEqual(ids[0],ids[1])

    def test_resume_and_completed_analysis(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            run=root/self.smoke.name
            run.mkdir()
            for name in ("manifest.json","config.json"):
                shutil.copy2(self.smoke/name,run/name)
            with sqlite3.connect(root/"queue.sqlite") as conn:
                conn.execute("CREATE TABLE jobs(id TEXT,status TEXT,config TEXT,experiment TEXT)")
                for i,job in enumerate(self.jobs):
                    model=self.models[job["model"]]
                    backend=PulseFixture({"alias":job["model"]},self.runtime)
                    with closing(CachedBackend(backend,root/"cache.sqlite",job["model"],12,self.runtime)) as cached:
                        if i==0:
                            job={**job,"pulse_chunk":1}
                            calls=iter([False,True,True])
                            self.assertFalse(run_job(run,self.data,job,cached,self.runtime,model,lambda:next(calls)))
                            path=run/"jobs"/job["job_id"]
                            with closing(RunStore(path)) as store:
                                self.assertEqual(len(store.steps("branches",4)),1)
                        self.assertTrue(run_job(run,self.data,job,cached,self.runtime,model,lambda:False))
                    path=run/"jobs"/job["job_id"]
                    rows=[json.loads(line) for line in (path/"metrics/pulse.jsonl").read_text().splitlines()]
                    self.assertEqual(len(rows),8)
                    self.assertTrue(all(r["execution_ok"] for r in rows))
                    conn.execute("INSERT INTO jobs VALUES(?,?,?,?)",(job["job_id"],"complete",json.dumps(job),run.name))
            report=analyze(run)
            self.assertTrue(report["quality_gate_passed"],report)
            self.assertFalse(report["primary_correction_ready"])
            with sqlite3.connect(root/"queue.sqlite") as c:
                c.execute("UPDATE jobs SET status='pending' WHERE id=?",(self.jobs[0]["job_id"],))
            self.assertFalse(analyze(run)["quality_gate_passed"])


if __name__=="__main__":
    unittest.main()
