"""Authorized staged S1 launch after source completion and GPU 0/1 handoff."""
import argparse
import fcntl
import json
import os
import sqlite3
import subprocess
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from reviewer_track.short_findings.register import MAIN,DATA,PREFIX,PROJECT
from reviewer_track.short_findings.reprioritize import status

ROOT=PROJECT/"runs/short_findings_s1_20261208"
GPU_PAIR="0,1"


def note(root,phase,**details):
    state={"time_kst":datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),"phase":phase,
           "gpus":[0,1],**details}
    path=root/"launch_status.json"
    old=json.loads(path.read_text()) if path.exists() else {}
    comparable=lambda d:{k:v for k,v in d.items() if k!="time_kst"}
    if comparable(state)!=comparable(old):
        print(json.dumps(state,ensure_ascii=False),flush=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(path)


def stage_counts(root,name):
    with sqlite3.connect((root/"queue/queue.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as conn:
        return dict(conn.execute("SELECT status,count(*) FROM jobs WHERE experiment=? GROUP BY status",(name,)))


def invoke(root,environment,kind,args):
    c=environment[kind]
    env={**os.environ,**c["env"],"CUDA_VISIBLE_DEVICES":GPU_PAIR if kind=="gpu" else "",
         "CUDA_DEVICE_ORDER":"PCI_BUS_ID","PYTHONDONTWRITEBYTECODE":"1"}
    return subprocess.run([c["python"],*args],cwd=root/"runtime",env=env).returncode


def release(root,stage):
    with sqlite3.connect(root/"queue/queue.sqlite",timeout=60) as c:
        c.execute("UPDATE jobs SET status='pending' WHERE experiment=? AND status='deferred'",(PREFIX+stage,))


def physical_gpu_free():
    result=subprocess.run(["nvidia-smi","-i",GPU_PAIR,"--query-gpu=index,memory.used,utilization.gpu",
                           "--format=csv,noheader,nounits"],capture_output=True,text=True)
    if result.returncode:
        return False,"GPU driver unavailable"
    values=[tuple(int(v.strip()) for v in line.split(",")) for line in result.stdout.splitlines() if line.strip()]
    free=len(values)==2 and all(memory<1024 and util<10 for _,memory,util in values)
    return free,values


def run_stage(root,env,stage):
    name=PREFIX+stage
    release(root,stage)
    note(root,"running",experiment=name,jobs=stage_counts(root,name))
    args=[str(root/"runtime/main.py"),"--runs-dir",str(root/"queue"),"--data-dir",str(DATA),
          "run","--experiment",name,"--gpus",GPU_PAIR]
    if invoke(root,env,"gpu",args):
        note(root,"stage_incomplete",experiment=name,jobs=stage_counts(root,name))
        return False
    path=root/"queue"/name
    if invoke(root,env,"cpu",[str(root/"runtime/pulse_analysis.py"),"--run",str(path)]):
        note(root,"analysis_incomplete",experiment=name)
        return False
    analysis=json.loads((path/"pulse_analysis/manifest.json").read_text())
    if not analysis["quality_gate_passed"]:
        note(root,"quality_gate_failed",experiment=name,analysis=analysis)
        return False
    note(root,"complete" if stage=="main" else "smoke_passed",experiment=name,analysis=analysis)
    return True


def main(root,interval,once):
    env=json.loads((root/"runtime_env.json").read_text())
    with (root/"supervisor.lock").open("a") as supervisor:
        try:
            fcntl.flock(supervisor,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("S1 supervisor already active.")
            return 2
        while True:
            current=status()
            s=current["sources"]
            if s.get("failed",0) or s.get("blocked",0):
                note(root,"source_error",sources=current)
                return 1
            if s.get("complete",0)!=20 or current["running"]:
                note(root,"waiting_sources",sources=current)
                if once:
                    return 2
                time.sleep(interval)
                continue
            with ExitStack() as stack:
                locked=True
                for gpu in (0,1):
                    handle=stack.enter_context((MAIN.parent/"locks"/f"gpu-{gpu}.lock").open("a"))
                    try:
                        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        locked=False
                        break
                if locked:
                    free,detail=physical_gpu_free()
                    if free:
                        for stage in ("smoke","main"):
                            if not run_stage(root,env,stage):
                                return 1
                        return 0
                    note(root,"waiting_physical_gpu",usage=detail,sources=current)
                else:
                    note(root,"waiting_original_worker_exit",sources=current)
            if once:
                return 2
            time.sleep(interval)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--interval",type=int,default=180)
    parser.add_argument("--once",action="store_true")
    args=parser.parse_args()
    raise SystemExit(main(args.root.resolve(),args.interval,args.once))
