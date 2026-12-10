"""Run matched LoRA TTA with configurable GPUs and a gated technical check."""
import argparse
import fcntl
import json
import os
import sqlite3
import subprocess
import time
from contextlib import ExitStack
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

from reviewer_track.tta_fixed_state.register import ROOT,DATA,PREFIX
from reviewer_track.scheduling.core_review import state,finalize
from reviewer_track.scheduling.core_schedule import TRACKS

OLD_QUEUES = (
    TRACKS["disclosure"].parent,
    TRACKS["reviewer"].parent,
    ROOT.parent/"short_findings_s1_20261208/queue",
)


def note(root, phase, gpus, **extra):
    value={"time_kst":datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
           "phase":phase,"gpus":list(gpus),**extra}
    p=root/"launch_status.json"
    old=json.loads(p.read_text()) if p.exists() else {}
    compare=lambda d:{k:v for k,v in d.items() if k!="time_kst"}
    if compare(old)!=compare(value):
        print(json.dumps(value,ensure_ascii=False),flush=True)
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2)+"\n")
    tmp.replace(p)


def counts(root,name):
    with sqlite3.connect((root/"queue/queue.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as c:
        return dict(c.execute("SELECT status,count(*) FROM jobs WHERE experiment=? GROUP BY status",(name,)))


def gpu_selection(gpus):
    return ",".join(str(gpu) for gpu in gpus)


def invoke(root,env,kind,args,gpus):
    c=env[kind]
    e={**os.environ,**c["env"],"CUDA_VISIBLE_DEVICES":gpu_selection(gpus) if kind=="gpu" else "",
       "CUDA_DEVICE_ORDER":"PCI_BUS_ID","PYTHONDONTWRITEBYTECODE":"1"}
    return subprocess.run([c["python"],*args],cwd=root/"runtime",env=e,start_new_session=True).returncode


def gpu_free(gpus):
    r=subprocess.run(["nvidia-smi","-i",gpu_selection(gpus),"--query-gpu=index,memory.used,utilization.gpu",
                      "--format=csv,noheader,nounits"],capture_output=True,text=True)
    if r.returncode:
        return False,"GPU driver unavailable"
    rows=[tuple(int(x.strip()) for x in line.split(",")) for line in r.stdout.splitlines() if line.strip()]
    return len(rows)==len(gpus) and all(mem<1024 and util<10 for _,mem,util in rows),rows


def lock_previous_workers(stack,gpus):
    for old in OLD_QUEUES:
        for gpu in gpus:
            path=old/"locks"/f"gpu-{gpu}.lock"
            if not path.exists():
                continue
            lock=stack.enter_context(path.open("a"))
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                return False
    return True


def run_stage(root,env,stage,gpus):
    name=PREFIX+stage
    with sqlite3.connect(root/"queue/queue.sqlite",timeout=60) as c:
        c.execute("UPDATE jobs SET status='pending' WHERE experiment=? AND status='deferred'",(name,))
    note(root,"running",gpus,experiment=name,jobs=counts(root,name))
    args=[str(root/"runtime/main.py"),"--runs-dir",str(root/"queue"),"--data-dir",str(DATA),
          "run","--experiment",name,"--gpus",gpu_selection(gpus)]
    if invoke(root,env,"gpu",args,gpus):
        note(root,"stage_incomplete",gpus,experiment=name,jobs=counts(root,name))
        return False
    run=root/"queue"/name
    if invoke(root,env,"cpu",[str(root/"runtime/tta_analysis.py"),"--run",str(run)],gpus):
        note(root,"analysis_incomplete",gpus,experiment=name)
        return False
    result=json.loads((run/"tta_analysis/manifest.json").read_text())
    if not result["quality_gate_passed"]:
        note(root,"quality_gate_failed",gpus,experiment=name,analysis=result)
        return False
    note(root,"complete" if stage=="main" else "smoke_passed",gpus,experiment=name,analysis=result)
    return True


def early_smoke(root,env,gpus,interval,once):
    while True:
        with ExitStack() as stack:
            if lock_previous_workers(stack,gpus):
                free,detail=gpu_free(gpus)
                if free:
                    return run_stage(root,env,"smoke",gpus)
                note(root,"waiting_smoke_gpu",gpus,usage=detail)
            else:
                note(root,"waiting_smoke_worker_exit",gpus)
        if once:
            return False
        time.sleep(interval)


def launch(root,interval,once,main_gpus=(2,3),smoke_gpus=(2,3),start_smoke_early=False):
    env=json.loads((root/"runtime_env.json").read_text())
    with (root/"supervisor.lock").open("a") as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("TTA supervisor already active.")
            return 2
        smoke_done=False
        if start_smoke_early:
            if not early_smoke(root,env,smoke_gpus,interval,once):
                return 1
            smoke_done=True
        while True:
            current=state("disclosure")
            c=current["core"]
            if c.get("failed",0) or c.get("blocked",0):
                note(root,"disclosure_error",main_gpus,disclosure=current)
                return 1
            if not current["core_complete"]:
                note(root,"waiting_disclosure",main_gpus,disclosure=current,smoke_complete=smoke_done)
                if once:
                    return 2
                time.sleep(interval)
                continue
            with ExitStack() as stack:
                if lock_previous_workers(stack,main_gpus):
                    free,detail=gpu_free(main_gpus)
                    if free:
                        if not finalize("disclosure"):
                            note(root,"disclosure_analysis_incomplete",main_gpus)
                            return 1
                        if not smoke_done and not run_stage(root,env,"smoke",smoke_gpus):
                            return 1
                        return 0 if run_stage(root,env,"main",main_gpus) else 1
                    note(root,"waiting_physical_gpu",main_gpus,usage=detail)
                else:
                    note(root,"waiting_original_worker_exit",main_gpus)
            if once:
                return 2
            time.sleep(interval)


def parse_gpus(value):
    gpus=tuple(int(x) for x in value.split(","))
    if not gpus or len(set(gpus))!=len(gpus) or any(gpu not in range(4) for gpu in gpus):
        raise argparse.ArgumentTypeError("Select distinct GPU IDs in 0,1,2,3.")
    return gpus


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--interval",type=int,default=180)
    parser.add_argument("--once",action="store_true")
    parser.add_argument("--gpus",type=parse_gpus,default=(2,3))
    parser.add_argument("--smoke-gpus",type=parse_gpus)
    parser.add_argument("--early-smoke",action="store_true")
    args=parser.parse_args()
    smoke_gpus=args.smoke_gpus or args.gpus[:2]
    if not set(smoke_gpus).issubset(args.gpus):
        parser.error("--smoke-gpus must be included in --gpus")
    raise SystemExit(launch(args.root.resolve(),args.interval,args.once,args.gpus,smoke_gpus,args.early_smoke))
