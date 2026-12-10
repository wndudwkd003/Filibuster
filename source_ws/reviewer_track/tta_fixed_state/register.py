"""Register a bounded, separate frozen-state LoRA comparison without touching live code."""
import argparse
import json
import hashlib
import os
import sqlite3
import subprocess
from pathlib import Path
from shutil import copy2,copytree,ignore_patterns

from reviewer_track.short_findings.register import PROJECT,MAIN,DATA,PILOT,read_sources

TRACK=Path(__file__).resolve().parent
S1=PROJECT/"runs/short_findings_s1_20261208"
ROOT=PROJECT/"runs/tta_recovery_20261209"
PREFIX="filibuster_tta_recovery_"
MODELS=["qwen35_9b","phi4_mini"]
SETTINGS={"rank":8,"alpha":16,"dropout":0.0,"learning_rate":0.0001,
          "gradient_steps":3,"train_tokens":256,"min_train_tokens":16,"max_claims":64}


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n")


def build(root):
    root.mkdir(parents=True)
    rt=root/"runtime"
    copytree(S1/"runtime",rt,ignore=ignore_patterns("__pycache__","*.pyc","source_manifest.json"))
    copy2(TRACK/"runner.py",rt/"filibuster/tta_fixed_runner.py")
    copy2(TRACK/"analysis.py",rt/"tta_analysis.py")
    for name in ("test_runtime.py","test_gradient.py","tokenizer_check.py"):
        if (TRACK/name).is_file():
            copy2(TRACK/name,rt/name)
    p=rt/"filibuster/runner.py";s=p.read_text()
    anchor='    mode = job["mode"]\n'
    p.write_text(s.replace(anchor,anchor+'''    if mode == "tta_fixed":
        from .tta_fixed_runner import run_tta_job
        return run_tta_job(run, data, job, backend, runtime, model, stopping)
''',1))
    p=rt/"filibuster/reporting.py";s=p.read_text()
    anchor='    if mode == "smoke":\n        return {"smoke": 1}\n'
    p.write_text(s.replace(anchor,anchor+'    if mode == "tta_fixed":\n        return {"branches": sample_count}\n',1))
    e=json.loads((S1/"runtime_env.json").read_text())
    for kind in ("cpu","gpu"):
        e[kind]["env"]["MPLCONFIGDIR"]=str(root/"matplotlib")
    write(root/"runtime_env.json",e)
    previous=json.loads((MAIN/"config.json").read_text())
    resources=previous["resources"]
    resources.update(available_gpus=[2,3],adaptation_session=True,request_batch=1,report_label="Fixed R16 matched LoRA TTA")
    base={"models":MODELS,"datasets":["hiddenbench"],"contexts":["sliding_window"],"mode":"tta_fixed",
          "variant":"tta_recovery","debate":{"num_agents":3,"max_rounds":16,"checkpoints":[16]},
          "generation":previous["generation"],"context_settings":previous["context_settings"],
          "information":{"datasets":[],"probe_rounds":[]},"interventions":{"actions":[],"rounds":[]},
          "resources":resources,"tta_settings":SETTINGS}
    inventory=[]
    for split,run,limit in (("pilot",PILOT,2),("main",MAIN,None)):
        sources=[row for row in read_sources(run) if row["job"]["model"] in MODELS]
        expected=2 if split=="pilot" else 10
        if len(sources)!=expected or any(row["status"]!="complete" for row in sources):
            raise ValueError(f"Expected {expected} completed archived {split} sources")
        stage_name="smoke" if split=="pilot" else "main"
        stages=[]
        for row in sources:
            j=row["job"]
            stage={"name":f"{stage_name}_{j['model']}_{j['seed']}","models":[j["model"]],"seeds":[j["seed"]],
                   "priority":0 if j["seed"]==42 else 10,"pulse_source_job":row["source_job"],"pulse_source_run":str(run),
                   "generation":j["generation"],"context_settings":j["context_settings"]}
            if limit is not None:
                stage["sample_limit"]=limit
            stages.append(stage)
            inventory.append({"split":split,"model":j["model"],"seed":j["seed"],"source_job":row["source_job"],"source_run":str(run)})
        plan={**base,"experiment":PREFIX+stage_name,"split":split,"seeds":[42] if split=="pilot" else [42,43,44,45,46],"stages":stages}
        write(rt/f"{stage_name}_tta_plan.json",plan)
    write(root/"source_inventory.json",inventory)
    cpu=e["cpu"];env={**os.environ,**cpu["env"],"CUDA_VISIBLE_DEVICES":"","PYTHONDONTWRITEBYTECODE":"1"}
    for stage in ("smoke","main"):
        subprocess.run([cpu["python"],str(rt/"main.py"),"--runs-dir",str(root/"queue"),"--data-dir",str(DATA),
                        "queue","add","--plan",str(rt/f"{stage}_tta_plan.json")],cwd=rt,env=env,check=True)
    with sqlite3.connect(root/"queue/queue.sqlite") as c:
        c.execute("UPDATE jobs SET status='deferred' WHERE status='pending'")
    write(root/"registration.json",{"status":"held_until_disclosure_complete","smoke_jobs":2,"main_jobs":10,
                              "main_cases":450,"logical_generations":5400,"maximum_update_events":2700,
                              "max_gradient_steps":8100,"gpu_pair":[2,3]})
    write(rt/"source_manifest.json",{str(p.relative_to(rt)):hashlib.sha256(p.read_bytes()).hexdigest()
          for p in sorted(rt.rglob("*")) if p.is_file()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    build(parser.parse_args().root.resolve())
