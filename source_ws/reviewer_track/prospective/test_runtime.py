"""End-to-end CPU fixture for the registered frozen runtime (no GPU)."""
import json
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from filibuster.backend import MockBackend
from filibuster.prospective_runner import run_diagnostic_job, prepare_case
from filibuster.runner import run_job
from filibuster.store import CachedBackend,RunStore
from diagnostic_analysis import analyze

class ProofFixture(MockBackend):
    def _response(self,request):
        return json.dumps({"answer":"True","reasoning":"Fixture only.","evidence":[]})


class RuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(__file__).resolve().parents[1]
        cls.data=cls.root/"data"
        cls.smoke=cls.root/"queue/filibuster_access_salience_smoke"
        with sqlite3.connect(cls.root/"queue/queue.sqlite") as conn:
            cls.jobs=[json.loads(c) for (c,) in conn.execute(
                "SELECT config FROM jobs WHERE experiment=?",(cls.smoke.name,))]
        cls.models=json.loads((cls.smoke/"models.json").read_text())
        cls.cases=[json.loads(line) for line in (cls.data/"proofwriter/smoke.jsonl").read_text().splitlines()]

    def test_exact_prompts_and_resume(self):
        job={**self.jobs[0],"diagnostic_chunk":1}
        runtime={"max_model_len":8192,"request_batch":24,"phase_batches":{"diagnostic":12}}
        model=self.models[job["model"]]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            run=root/"fixture"
            run.mkdir()
            shutil.copy2(self.smoke/"manifest.json",run/"manifest.json")
            fixture=ProofFixture({"alias":job["model"]},runtime)
            with closing(CachedBackend(fixture,root/"cache.sqlite","fixture",24,runtime)) as backend:
                requests,checks=prepare_case(self.cases[0],job,backend)
                self.assertEqual(len(requests),12)
                self.assertTrue(all(c["request_valid"] for c in checks.values()))
                for family in ("access","cue"):
                    by_family=[(req,checks[key]) for key,req in requests.items() if key[0]==family]
                    self.assertEqual(len({c["expected_input_tokens"] for _,c in by_family}),1)
                    self.assertEqual(len({req.seed for req,_ in by_family}),1)
                    self.assertTrue(all(req.structured_json for req,_ in by_family))
                calls=iter([False,True])
                self.assertFalse(run_job(run,self.data,job,backend,runtime,model,lambda:next(calls)))
                path=run/"jobs"/job["job_id"]
                with closing(RunStore(path)) as store:
                    self.assertEqual(len(store.steps("branches",0)),1)
                first=fixture.stats()["model_calls"]
                self.assertTrue(run_job(run,self.data,job,backend,runtime,model,lambda:False))
                self.assertEqual(fixture.stats()["model_calls"]-first,12)
                rows=[json.loads(line) for line in (path/"metrics/diagnostics.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows),24)
                self.assertTrue(all(row["execution_ok"] and row["format_ok"] for row in rows))

    def test_analyzer_completed_vs_interim(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            run=root/self.smoke.name
            run.mkdir()
            for name in ("manifest.json","config.json"):
                shutil.copy2(self.smoke/name,run/name)
            runtime={"max_model_len":8192,"request_batch":24,"phase_batches":{"diagnostic":12}}
            with sqlite3.connect(root/"queue.sqlite") as conn:
                conn.execute("CREATE TABLE jobs(id TEXT,status TEXT,config TEXT,experiment TEXT)")
                for job in self.jobs:
                    model=self.models[job["model"]]
                    fixture=ProofFixture({"alias":job["model"]},runtime)
                    with closing(CachedBackend(fixture,root/"cache.sqlite",job["model"],24,runtime)) as backend:
                        self.assertTrue(run_diagnostic_job(run,self.data,job,backend,runtime,model,lambda:False))
                    conn.execute("INSERT INTO jobs VALUES(?,?,?,?)",(job["job_id"],"complete",json.dumps(job),run.name))
            summary=analyze(run)
            self.assertTrue(summary["quality_gate_passed"])
            self.assertFalse(summary["primary_correction_ready"])
            with sqlite3.connect(root/"queue.sqlite") as conn:
                conn.execute("UPDATE jobs SET status='pending' WHERE id=?",(self.jobs[0]["job_id"],))
            self.assertFalse(analyze(run)["quality_gate_passed"])
            # The same synthetic fixture can check the final-family bookkeeping
            # without pretending it is a scientific confirmation.
            with sqlite3.connect(root/"queue.sqlite") as conn:
                conn.execute("UPDATE jobs SET status='complete'")
            config=json.loads((run/"config.json").read_text())
            config["split"]="confirmation"
            (run/"config.json").write_text(json.dumps(config))
            manifest=json.loads((run/"manifest.json").read_text())
            manifest["proofwriter"]["splits"]["confirmation"]=manifest["proofwriter"]["splits"]["smoke"]
            (run/"manifest.json").write_text(json.dumps(manifest))
            self.assertTrue(analyze(run)["primary_correction_ready"])
            self.assertTrue((run/"diagnostic_analysis/arm_heatmap.png").is_file())

if __name__=="__main__":
    unittest.main()
