"""Freeze the short-study runtime with references to the original source jobs."""
import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
from pathlib import Path
from shutil import copy2,copytree,ignore_patterns

TRACK=Path(__file__).resolve().parent
PROJECT=TRACK.parents[1]
REVIEW_ROOT=PROJECT/"runs/reviewer_accept_gpu01_20261204"
MAIN=REVIEW_ROOT/"queue/filibuster_accept_main_4090"
PILOT=PROJECT/"runs/restart_gpu23_20261125_174248/filibuster_medium_pilot_cleared_4090"
DATA=PROJECT/"data_expanded"
PREFIX="filibuster_s1_pulse_"
MODELS=["qwen35_9b","gemma4_12b","ministral3_8b","phi4_mini"]


def read_sources(run):
    with sqlite3.connect((run.parent/"queue.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as c:
        rows=c.execute("SELECT id,status,config FROM jobs WHERE experiment=?",(run.name,)).fetchall()
    result=[]
    for jid,status,c in rows:
        job=json.loads(c)
        if (job["dataset"]=="hiddenbench" and job["mode"]=="debate" and job["variant"]=="default"
            and job["context"]=="full_history" and job["debate"]["max_rounds"]==16):
            result.append({"job":job,"source_job":jid,"status":status})
    return result


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n")


def build(root):
    root.mkdir(parents=True)
    runtime=root/"runtime"
    copytree(REVIEW_ROOT/"runtime",runtime,ignore=ignore_patterns("__pycache__","*.pyc","source_manifest.json"))
    copy2(TRACK/"pulse_runner.py",runtime/"filibuster/pulse_runner.py")
    copy2(TRACK/"pulse_analysis.py",runtime/"pulse_analysis.py")
    for filename in ("test_pulse_runtime.py","tokenizer_check.py"):
        file=TRACK/filename
        if file.is_file():
            copy2(file,runtime/filename)
    p=runtime/"filibuster/runner.py"
    s=p.read_text()
    anchor='    mode = job["mode"]\n'
    if s.count(anchor)!=1:
        raise ValueError("Frozen runner entry point changed")
    p.write_text(s.replace(anchor,anchor+'''    if mode == "pulse":
        from .pulse_runner import run_pulse_job
        return run_pulse_job(run, data, job, backend, runtime, model, stopping)
''',1))
    p=runtime/"filibuster/reporting.py"
    s=p.read_text()
    anchor='    if mode == "smoke":\n        return {"smoke": 1}\n'
    p.write_text(s.replace(anchor,anchor+'    if mode == "pulse":\n        return {"branches": 2 * sample_count}\n',1))
    env=json.loads((REVIEW_ROOT/"runtime_env.json").read_text())
    for kind in ("cpu","gpu"):
        env[kind]["env"]["MPLCONFIGDIR"]=str(root/"matplotlib")
    write(root/"runtime_env.json",env)
    previous=json.loads((MAIN/"config.json").read_text())
    resources=previous["resources"]
    resources.update(available_gpus=[0,1,2,3],report_label="S1 equal-dose evidence pulse")
    base={"models":MODELS,"datasets":["hiddenbench"],"contexts":["full_history"],"mode":"pulse",
          "variant":"equal_dose_pulse","debate":{"num_agents":3,"max_rounds":16,"checkpoints":[4,16]},
          "information":{"datasets":[],"probe_rounds":[]},"interventions":{"actions":[],"rounds":[]},
          "generation":previous["generation"],"context_settings":previous["context_settings"],"resources":resources,
          "pulse_chunk":4}
    inventory=[]
    for split,sources,source_run,limit in (("pilot",read_sources(PILOT),PILOT,2),("main",read_sources(MAIN),MAIN,None)):
        expected=4 if split=="pilot" else 20
        if len(sources)!=expected or (split=="pilot" and any(row["status"]!="complete" for row in sources)):
            raise ValueError(f"Unexpected source panel {split}: {len(sources)}/{expected}")
        suffix="smoke" if split=="pilot" else "main"
        stages=[]
        for row in sources:
            job=row["job"]
            stage={"name":f"{suffix}_{job['model']}_{job['seed']}","models":[job["model"]],"seeds":[job["seed"]],
                   "priority":0 if job["seed"]==42 else 10,"pulse_source_job":row["source_job"],
                   "pulse_source_run":str(source_run),"generation":job["generation"],"context_settings":job["context_settings"]}
            if limit is not None:
                stage["sample_limit"]=limit
            stages.append(stage)
            inventory.append({"split":split,"model":job["model"],"seed":job["seed"],"source_job":row["source_job"],
                              "source_run":str(source_run),"status_at_registration":row["status"]})
        plan={**base,"experiment":PREFIX+suffix,"split":split,"seeds":[42] if split=="pilot" else [42,43,44,45,46],"stages":stages}
        write(runtime/f"{suffix}_plan.json",plan)
    write(root/"source_inventory.json",inventory)
    write(runtime/"source_manifest.json",{str(p.relative_to(runtime)):hashlib.sha256(p.read_bytes()).hexdigest()
          for p in sorted(runtime.rglob("*")) if p.is_file()})
    setup=env["cpu"]
    e={**os.environ,**setup["env"],"CUDA_VISIBLE_DEVICES":"","PYTHONDONTWRITEBYTECODE":"1"}
    for suffix in ("smoke","main"):
        subprocess.run([setup["python"],str(runtime/"main.py"),"--runs-dir",str(root/"queue"),"--data-dir",str(DATA),
                        "queue","add","--plan",str(runtime/f"{suffix}_plan.json")],cwd=runtime,env=e,check=True)
    with sqlite3.connect(root/"queue/queue.sqlite") as c:
        c.execute("UPDATE jobs SET status='deferred' WHERE status='pending'")
    write(root/"registration.json",{"status":"held_for_source_completion","smoke_jobs":4,"main_jobs":20,
                                   "main_logical_calls":10800,"source_jobs":20,"source_queue":str(MAIN.parent/"queue.sqlite")})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    build(parser.parse_args().root.resolve())
