"""Exact chat-template preflight with pinned local tokenizers, no model weights."""
import argparse
import json
import sqlite3
from pathlib import Path
from contextlib import closing
from filibuster.backend import _ChatBackend
from filibuster.prospective_runner import prepare_case
from filibuster.queue import model_runtime
from filibuster.store import write_json


def check(root, split):
    queue=root/"queue"
    run=queue/"filibuster_access_salience_smoke"
    models=json.loads((run/"models.json").read_text())
    cases=[json.loads(line) for line in (root/"data/proofwriter"/f"{split}.jsonl").read_text().splitlines()]
    with closing(sqlite3.connect(queue/"queue.sqlite")) as conn:
        jobs=[json.loads(row[0]) for row in conn.execute("SELECT config FROM jobs WHERE experiment=?",(run.name,))]
    rows=[]
    for job in jobs:
        model=models[job["model"]]
        backend=_ChatBackend(model,model_runtime(job))
        backend.tokenizer=backend.load_hf_tokenizer(model["repo_id"],revision=model["revision"],
            trust_remote_code=model.get("trust_remote_code",False),local_files_only=True)
        for case in cases:
            requests,checks=prepare_case(case,job,backend)
            for family in ("access","cue"):
                selected=[v for (f,a),v in checks.items() if f==family]
                rows.append({"model":job["model"],"item":case["id"],"family":family,
                             "exact":all(c["request_valid"] for c in selected),
                             "input_lengths":[c["expected_input_tokens"] for c in selected]})
        print(job["model"],sum(r["exact"] for r in rows if r["model"]==job["model"]),2*len(cases),flush=True)
    report={"split":split,"slots":len(rows),"exact_slots":sum(row["exact"] for row in rows),"details":rows}
    write_json(root/f"tokenizer_preflight_{split}.json",report)
    print("exact",report["exact_slots"],"/",report["slots"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--split",choices=("smoke","dev"),default="smoke")
    args=parser.parse_args()
    check(args.root.resolve(),args.split)
