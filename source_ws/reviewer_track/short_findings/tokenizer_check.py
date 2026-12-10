"""Exact full-history token match with local pinned tokenizers only (CPU)."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from filibuster.backend import _ChatBackend
from filibuster.data import load_samples,assign_agents
from filibuster.pulse_runner import pair_requests,read_source
from filibuster.queue import model_runtime
from filibuster.schema import stable_id
from filibuster.store import write_json


def check(root,data):
    rows=[]
    queue=root/"queue"
    for suffix in ("smoke","main"):
        run=queue/f"filibuster_s1_pulse_{suffix}"
        models=json.loads((run/"models.json").read_text())
        with closing(sqlite3.connect(queue/"queue.sqlite")) as c:
            jobs=[json.loads(row[0]) for row in c.execute(
                "SELECT config FROM jobs WHERE experiment=? AND json_extract(config,'$.seed')=42",(run.name,))]
        for job in jobs:
            model=models[job["model"]]
            backend=_ChatBackend(model,model_runtime(job))
            backend.tokenizer=backend.load_hf_tokenizer(model["repo_id"],revision=model["revision"],
                trust_remote_code=model.get("trust_remote_code",False),local_files_only=True)
            cases=[assign_agents(s,3) for s in load_samples(data,"hiddenbench",job["split"])]
            cases=sorted(cases,key=lambda s:stable_id(job["sampling"]["seed"],s.dataset,s.id))[:2]
            archive=read_source(job,cases)
            for sample in cases:
                for step in (4,16):
                    _,audit=pair_requests(sample,archive[sample.id],step,job,backend)
                    rows.append({"split":job["split"],"model":job["model"],"item":sample.id,
                                 "round":step,"match":audit["matched"],"agents":audit["agents"]})
            print(suffix,job["model"],sum(r["match"] for r in rows if r["split"]==job["split"] and r["model"]==job["model"]),"/4",flush=True)
    result={"states":len(rows),"matched_states":sum(r["match"] for r in rows),"pairs":3*len(rows),
            "matched_pairs":sum(a["request_valid"] for r in rows for a in r["agents"]),"details":rows}
    write_json(root/"tokenizer_preflight.json",result)
    print("matched",result["matched_states"],"/",result["states"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    args=parser.parse_args()
    check(args.root.resolve(),args.data.resolve())
