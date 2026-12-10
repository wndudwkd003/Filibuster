"""Launch the registered diagnostic only after its GPU pair finishes core work."""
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

from reviewer_track.scheduling.core_schedule import TRACKS, read_jobs, review_status
from reviewer_track.scheduling.core_review import finalize

ROOT=Path(__file__).resolve().parents[2]/"runs/prospective_control_20261207"
PREFIX="filibuster_access_salience_"


def core_state(track):
    run=TRACKS[track]
    with sqlite3.connect((run.parent/"queue.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as conn:
        conn.row_factory=sqlite3.Row
        return review_status(track,read_jobs(conn,run))


def launch_status(root,phase,**details):
    value={"time_kst":datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),"phase":phase,**details}
    (root/"launch_status.json").write_text(json.dumps(value,indent=2)+"\n")
    print(json.dumps(value,ensure_ascii=False),flush=True)


def release_stage(root,split):
    with sqlite3.connect(root/"queue/queue.sqlite",timeout=60) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("UPDATE jobs SET status='pending' WHERE experiment=? AND status='deferred'",(PREFIX+split,))


def invoke(root,gpus,environment,kind,command):
    setup=environment[kind]
    env={**os.environ,**setup["env"],"CUDA_VISIBLE_DEVICES":gpus if kind=="gpu" else "",
         "CUDA_DEVICE_ORDER":"PCI_BUS_ID","PYTHONDONTWRITEBYTECODE":"1"}
    return subprocess.run([setup["python"],*command],cwd=root/"runtime",env=env).returncode


def run(root,gpus,wait):
    track="reviewer" if gpus=="0,1" else "disclosure"
    environment=json.loads((root/"runtime_env.json").read_text())
    while True:
        state=core_state(track)
        if state["core_complete"]:
            break
        launch_status(root,"waiting_core",gpus=gpus,core=state)
        if not wait or state["core"].get("failed",0) or state["core"].get("blocked",0):
            return 2
        time.sleep(300)
    if not finalize(track):
        launch_status(root,"core_analysis_incomplete",gpus=gpus)
        return 2
    # Hold the existing queue slot locks throughout the handoff, in addition to
    # the new queue's own worker locks. The other GPU pair is untouched.
    old_root=TRACKS[track].parent
    with ExitStack() as locks:
        for gpu in gpus.split(","):
            old_lock=old_root/"locks"/f"gpu-{gpu}.lock"
            handle=locks.enter_context(old_lock.open("a"))
            try:
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                launch_status(root,"old_worker_still_owns_gpu",gpus=gpus,gpu=gpu)
                return 2
        handoff=locks.enter_context((root/"launch.lock").open("a"))
        try:
            fcntl.flock(handoff,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            launch_status(root,"another_launcher_active",gpus=gpus)
            return 2
        for split in ("smoke","dev","confirmation"):
            name=PREFIX+split
            release_stage(root,split)
            launch_status(root,"running",gpus=gpus,experiment=name)
            cmd=[str(root/"runtime/main.py"),"--runs-dir",str(root/"queue"),"--data-dir",str(root/"data"),
                 "run","--experiment",name,"--gpus",gpus]
            if invoke(root,gpus,environment,"gpu",cmd):
                launch_status(root,"worker_incomplete",gpus=gpus,experiment=name)
                return 1
            path=root/"queue"/name
            if invoke(root,gpus,environment,"cpu",[str(root/"runtime/diagnostic_analysis.py"),"--run",str(path)]):
                launch_status(root,"analysis_incomplete",gpus=gpus,experiment=name)
                return 1
            result=json.loads((path/"diagnostic_analysis/manifest.json").read_text())
            if not result["quality_gate_passed"]:
                launch_status(root,"quality_gate_failed",gpus=gpus,experiment=name,result=result)
                return 1
            if split=="confirmation":
                launch_status(root,"complete",gpus=gpus,experiment=name,result=result)
                return 0
            launch_status(root,"quality_gate_passed",gpus=gpus,experiment=name,result=result)
    return 0


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--gpus",choices=("0,1","2,3"),required=True)
    parser.add_argument("--wait-core",action="store_true")
    args=parser.parse_args()
    raise SystemExit(run(args.root.resolve(),args.gpus,args.wait_core))
