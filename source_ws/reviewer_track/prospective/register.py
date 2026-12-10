"""Freeze a separate diagnostic runtime and register technical/dev/main stages."""
import argparse
import json
from hashlib import file_digest,sha256
from pathlib import Path
from shutil import copy2,copytree,ignore_patterns
import os
import subprocess
import sqlite3

TRACK=Path(__file__).resolve().parent
PROJECT=TRACK.parents[1]
REVIEW=PROJECT/"runs/reviewer_accept_gpu01_20261204"
PANEL=PROJECT/"runs/consolidated_20261207/prospective_panel"
PREFIX="filibuster_access_salience_"
MODELS=["qwen35_9b","gemma4_12b","ministral3_8b","phi4_mini"]


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n")


def prepare_data(root):
    data=root/"data/proofwriter"
    data.mkdir(parents=True)
    manifest=json.loads((PANEL/"manifest.json").read_text())
    splits={}
    for split in ("dev","confirmation"):
        path=PANEL/f"{split}.jsonl"
        if digest(path)!=manifest["sha256"][split]:
            raise ValueError(f"Frozen panel checksum mismatch: {path}")
        copy2(path,data/path.name)
        cases=[json.loads(line) for line in (data/path.name).read_text().splitlines()]
        splits[split]={"count":len(cases),"ids":[c["id"] for c in cases],"sha256":digest(data/path.name)}
    dev=[json.loads(line) for line in (data/"dev.jsonl").read_text().splitlines()]
    smoke=[next(c for c in dev if c["answer"]==answer) for answer in ("true","false")]
    (data/"smoke.jsonl").write_text("".join(json.dumps(c,ensure_ascii=False)+"\n" for c in smoke))
    splits["smoke"]={"count":len(smoke),"ids":[c["id"] for c in smoke],"sha256":digest(data/"smoke.jsonl")}
    write(data/"manifest.json",{"identity":{"dataset":"proofwriter","design":manifest["version"],
                "source":str(PANEL),"source_panel":manifest},"splits":splits})


def prepare_runtime(root):
    runtime=root/"runtime"
    copytree(REVIEW/"runtime",runtime,ignore=ignore_patterns("__pycache__","*.pyc","source_manifest.json"))
    for source,target in [("diagnostic_runner.py","filibuster/prospective_runner.py"),
                          ("controls.py","filibuster/prospective_controls.py"),
                          ("analyze.py","diagnostic_analysis.py"),("test_runtime.py","test_prospective_runtime.py"),("tokenizer_preflight.py","tokenizer_preflight.py")]:
        copy2(TRACK/source,runtime/target)
    runner=runtime/"filibuster/runner.py"
    source=runner.read_text()
    anchor='    mode = job["mode"]\n'
    if source.count(anchor)!=1:
        raise ValueError("Unexpected frozen reviewer runner entry point")
    runner.write_text(source.replace(anchor,anchor+'''    if mode == "diagnostic":
        from .prospective_runner import run_diagnostic_job
        return run_diagnostic_job(run, data, job, backend, runtime, model, stopping)
''',1))
    reporting=runtime/"filibuster/reporting.py"
    source=reporting.read_text()
    anchor='    if mode == "smoke":\n        return {"smoke": 1}\n'
    reporting.write_text(source.replace(anchor,anchor+'    if mode == "diagnostic":\n        return {"branches": sample_count}\n',1))
    environment=json.loads((REVIEW/"runtime_env.json").read_text())
    for kind in ("cpu","gpu"):
        environment[kind]["env"]["MPLCONFIGDIR"]=str(root/"matplotlib")
    write(root/"runtime_env.json",environment)
    # Copy the actual deployed, model-specific resource profile, not nominal B200 settings.
    old=json.loads((REVIEW/"queue/filibuster_accept_main_4090/config.json").read_text())
    resources=old["resources"]
    resources.update(available_gpus=[0,1,2,3],report_label="Controlled evidence and cue diagnostic")
    resources.setdefault("phase_batches",{})["diagnostic"]=24
    for model,override in resources.get("model_overrides",{}).items():
        override.setdefault("phase_batches",{})["diagnostic"]=12 if model=="gemma4_12b" else 24
    base={"models":MODELS,"datasets":["proofwriter"],"contexts":["no_history"],"mode":"diagnostic",
          "variant":"access_salience_cue","debate":{"num_agents":1,"max_rounds":0,"checkpoints":[0]},
          "generation":{"temperature":0.7,"top_p":0.95,"thinking":False,"max_new_tokens":160,"structured_json":True},
          "context_settings":{"budget":8192},"information":{"datasets":[],"probe_rounds":[]},
          "interventions":{"actions":[],"rounds":[]},"resources":resources,"diagnostic_chunk":4}
    for split in ("smoke","dev","confirmation"):
        seeds=[42,43,44,45,46] if split=="confirmation" else [42]
        plan={**base,"experiment":PREFIX+split,"split":split,"seeds":seeds,
              "stages":[{"name":split+"_seed42","seeds":[42],"priority":0}]}
        if split=="confirmation":
            plan["stages"].append({"name":"confirmation_remaining","seeds":seeds[1:],"priority":10})
        write(runtime/f"{split}_plan.json",plan)
    write(runtime/"source_manifest.json",{str(p.relative_to(runtime)):sha256(p.read_bytes()).hexdigest()
             for p in sorted(runtime.rglob("*")) if p.is_file()})
    return environment


def cpu_register(root,environment):
    setup=environment["cpu"]
    runtime=root/"runtime"
    env={**os.environ,**setup["env"],"CUDA_VISIBLE_DEVICES":"","PYTHONDONTWRITEBYTECODE":"1"}
    for split in ("smoke","dev","confirmation"):
        command=[setup["python"],str(runtime/"main.py"),"--runs-dir",str(root/"queue"),"--data-dir",str(root/"data"),
                 "queue","add","--plan",str(runtime/f"{split}_plan.json")]
        subprocess.run(command,cwd=runtime,env=env,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    root=args.root.resolve()
    root.mkdir(parents=True)
    prepare_data(root)
    environment=prepare_runtime(root)
    cpu_register(root,environment)
    with sqlite3.connect(root/"queue/queue.sqlite") as conn:
        conn.execute("UPDATE jobs SET status='deferred' WHERE status='pending'")
    write(root/"registration.json",{"status":"registered_not_launched","experiments":[PREFIX+s for s in ("smoke","dev","confirmation")],
           "launch_gate":"core panel complete on selected physical pair; smoke and dev quality gates before confirmation",
           "runtime":str(root/"runtime"),"queue":str(root/"queue")})


if __name__=="__main__":
    main()
