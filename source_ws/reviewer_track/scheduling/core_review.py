"""Current finite-budget status; finalize a completed core without deferred jobs."""
import argparse
import json
import os
import sqlite3
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from reviewer_track.freeze_results import freeze
from reviewer_track.scheduling.core_schedule import ROOT,TRACKS,read_jobs,review_status,core_priority

RECORD=ROOT/"runs/finite_budget_20261207"
NEW=ROOT/"runs/prospective_control_20261207"


def state(track):
    run=TRACKS[track]
    with sqlite3.connect((run.parent/"queue.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as conn:
        conn.row_factory=sqlite3.Row
        rows=read_jobs(conn,run)
    result=review_status(track,rows)
    result["running"]=[]
    result["core_by_variant"]=dict()
    for row in rows:
        config=json.loads(row["config"])
        if core_priority(track,config) is None:
            continue
        kind=config["variant"]+("/"+config["context"] if config["variant"]=="default" else "")
        result["core_by_variant"].setdefault(kind,Counter())[row["status"]]+=1
        if row["status"]=="running":
            result["running"].append({**{k:config[k] for k in ("model","variant","seed","context")},"worker":row["worker"]})
    return result


def status():
    result={track:state(track) for track in TRACKS}
    with sqlite3.connect((NEW/"queue/queue.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as conn:
        rows=conn.execute("SELECT experiment,status,count(*) FROM jobs GROUP BY experiment,status").fetchall()
    result["prospective"]={}
    for name,condition,total in rows:
        result["prospective"].setdefault(name,{})[condition]=total
    result["time_kst"]=datetime.now(ZoneInfo("Asia/Seoul")).isoformat()
    (RECORD/"live_status.json").write_text(json.dumps(result,indent=2)+"\n")
    lines=["# 유한 예산 실험 진행",f"- {result['time_kst']}", "",
           "| 트랙 | 핵심 완료/총계 | 실행 | 대기 | 후순위 보류 |","|---|---:|---:|---:|---:|"]
    for track in TRACKS:
        z=result[track]
        c=z["core"]
        lines.append(f"| {track} | {c.get('complete',0)}/{z['core_total']} | {c.get('running',0)} | {c.get('pending',0)} | {z['deferred_scope'].get('deferred',0)} |")
    lines+=["","GPU 재배정은 핵심 패널이 완료된 뒤에만 허용한다. 보류는 실패/삭제가 아니다.","","## 핵심 작업"]
    for track in TRACKS:
        z=result[track]
        lines.append(f"### {track}")
        for key,counts in z["core_by_variant"].items():
            lines.append(f"- {key}: {counts.get('complete',0)}/{sum(counts.values())} 완료")
        for job in z["running"]:
            lines.append(f"- 실행: {job['worker']} · {job['model']} · {job['variant']} · {job['context']} · seed {job['seed']}")
    lines+=["","## 새 통제 실험"]
    for name,counts in result["prospective"].items():
        lines.append(f"- {name}: {dict(counts)}")
    (RECORD/"live_status.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
    return result


def finalize(track):
    if not state(track)["core_complete"]:
        return False
    run=TRACKS[track]
    destination=RECORD/f"{track}_completed"
    marker=destination/"analysis_complete.json"
    if marker.exists():
        return True
    if not (destination/"snapshot.json").exists():
        freeze(destination,{track:run})
    snapshot=destination/track/run.name
    if track=="reviewer":
        runtime=ROOT/"runs/reviewer_accept_gpu01_20261204"
        environment=json.loads((runtime/"runtime_env.json").read_text())["cpu"]
        command=[environment["python"],str(runtime/"runtime/review_analysis.py"),"--run",str(snapshot)]
        cwd=runtime/"runtime"
    else:
        environment=json.loads((run.parent/"filibuster_medium_pilot_cleared_4090/followup/runtime.json").read_text())["cpu"]
        command=[environment["python"],str(ROOT/"reviewer_track/scheduling/disclosure_analysis.py"),
                 "--run",str(snapshot),"--output",str(destination/"disclosure_analysis")]
        cwd=ROOT
    env={**os.environ,**environment["env"],"CUDA_VISIBLE_DEVICES":"","PYTHONDONTWRITEBYTECODE":"1",
         "PYTHONPATH":str(cwd)+":"+environment["env"].get("PYTHONPATH",""),"OMP_NUM_THREADS":"1"}
    if subprocess.run(command,cwd=cwd,env=env).returncode:
        return False
    marker.write_text(json.dumps({"track":track,"core_complete":True,"snapshot":str(snapshot),
         "time_kst":datetime.now(ZoneInfo("Asia/Seoul")).isoformat()},indent=2)+"\n")
    return True


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finalize",choices=tuple(TRACKS))
    args=parser.parse_args()
    status()
    if args.finalize:
        print("finalized" if finalize(args.finalize) else "core not complete or analysis failed")
