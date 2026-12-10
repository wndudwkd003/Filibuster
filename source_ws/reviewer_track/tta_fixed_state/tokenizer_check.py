"""Check real archived prompts and target token parity without model weights."""
import argparse
import json
import sqlite3
from pathlib import Path
from contextlib import closing
from filibuster.backend import _ChatBackend
from filibuster.contexts import make_context
from filibuster.data import load_samples,assign_agents
from filibuster.engine import turns_in
from filibuster.pulse_runner import read_source
from filibuster.queue import model_runtime
from filibuster.schema import stable_id
from filibuster.store import CachedBackend,write_json
from filibuster.tta_fixed_runner import build_agent


def check(root,data):
    rows=[]
    for stage in ("smoke","main"):
        run=root/"queue"/f"filibuster_tta_recovery_{stage}"
        models=json.loads((run/"models.json").read_text())
        with closing(sqlite3.connect(run.parent/"queue.sqlite")) as c:
            jobs=[json.loads(conf) for conf, in c.execute("SELECT config FROM jobs WHERE experiment=? AND json_extract(config,'$.seed')=42",(run.name,))]
        for job in jobs:
            model=models[job["model"]]
            runtime=model_runtime(job)
            base=_ChatBackend(model,runtime)
            base.tokenizer=base.load_hf_tokenizer(model["repo_id"],revision=model["revision"],
                  trust_remote_code=model.get("trust_remote_code",False),local_files_only=True)
            samples=[assign_agents(s,3) for s in load_samples(data,"hiddenbench",job["split"])]
            samples=sorted(samples,key=lambda s:stable_id(job["sampling"]["seed"],s.dataset,s.id))[:2]
            records=read_source({**job,"context":"full_history"},samples)
            with closing(CachedBackend(base,root/"tokenizer_fixture.sqlite",job["model"],1,runtime)) as backend:
                window=make_context("sliding_window",job["context_settings"],backend)
                for sample in samples:
                    history=[turns_in(records[sample.id][step]) for step in range(17)]
                    for agent in range(3):
                        requests,targets,audit=build_agent(sample,agent,history,job,backend,window)
                        rows.append({"stage":stage,"model":job["model"],"item":sample.id,"agent":agent,
                            "matched":audit["matched"],"training_tokens":len(targets["raw"]),
                            "eligible":targets["eligible"],"target_equal":len(targets["raw"])==len(targets["selective"]),
                            "prompt_identical":requests["frozen"]==requests["raw_tta"]==requests["selective_tta"]})
            current=[r for r in rows if r["model"]==job["model"] and r["stage"]==stage]
            print(stage,job["model"],"prompt",sum(r["matched"] for r in current),"/",len(current),
                  "training_eligible",sum(r["eligible"] for r in current),flush=True)
    result={"agent_states":len(rows),"matched":sum(r["matched"] and r["target_equal"] and r["prompt_identical"] for r in rows),
            "eligible":sum(r["eligible"] for r in rows),"details":rows}
    write_json(root/"tokenizer_preflight.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    args=parser.parse_args()
    check(args.root.resolve(),args.data.resolve())
