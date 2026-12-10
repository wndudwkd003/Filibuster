"""Concise live short-study status, including deferred older work."""
import json
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from reviewer_track.short_findings.register import PROJECT,PREFIX
from reviewer_track.short_findings.reprioritize import status
from reviewer_track.scheduling.core_review import state

ROOT=PROJECT/"runs/short_findings_s1_20261208"


def report():
    source=status()
    disclosure=state("disclosure")
    with sqlite3.connect((ROOT/"queue/queue.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as c:
        rows=c.execute("SELECT experiment,status,count(*) FROM jobs GROUP BY experiment,status").fetchall()
        running=[(j,w,json.loads(conf)) for j,w,conf in c.execute("SELECT id,worker,config FROM jobs WHERE status='running'")]
    stages={}
    for name,s,count in rows:
        stages.setdefault(name,Counter())[s]=count
    launch=json.loads((ROOT/"launch_status.json").read_text()) if (ROOT/"launch_status.json").is_file() else {}
    now=datetime.now(ZoneInfo("Asia/Seoul")).isoformat()
    lines=["# Short/Findings 진행 상황",f"- {now}","",
           "| 실험 | 완료/계획 | 실행 | 대기 | 보류 |","|---|---:|---:|---:|---:|"]
    def line(label,counts,total):
        lines.append(f"| {label} | {counts.get('complete',0)}/{total} | {counts.get('running',0)} | {counts.get('pending',0)} | {counts.get('deferred',0)} |")
    line("GPU 0·1 Full History source",source["sources"],20)
    line("GPU 2·3 Early/Late/Sham",disclosure["core"],36)
    line("S1 smoke",stages.get(PREFIX+"smoke",{}),4)
    line("S1 main",stages.get(PREFIX+"main",{}),20)
    lines+=["",f"- 기존 reviewer의 다른 작업: 완료 {source['other'].get('complete',0)}, 실행 {source['other'].get('running',0)}, 보류 {source['other'].get('deferred',0)}",
            f"- S1 자동 감독 상태: {launch.get('phase','registered')}", "", "## 실행 중"]
    for job in source["running"]+disclosure["running"]:
        lines.append(f"- {job['worker']} · {job['model']} · {job['variant']} · {job['context']} · seed {job['seed']}")
    for jid,w,job in running:
        lines.append(f"- {w} · {job['model']} · {job['variant']} · seed {job['seed']}")
    for stage in ("smoke","main"):
        out=ROOT/"queue"/(PREFIX+stage)/"pulse_analysis"
        if (out/"findings.md").exists():
            lines.append(f"- [{stage} 결과](queue/{PREFIX+stage}/pulse_analysis/findings.md)")
    tta=PROJECT/"runs/tta_recovery_20261209"
    q=tta/"queue/queue.sqlite"
    if q.exists():
        with sqlite3.connect(q.resolve().as_uri()+"?mode=ro",uri=True) as c:
            tta_rows=c.execute("SELECT experiment,status,count(*) FROM jobs GROUP BY experiment,status").fetchall()
            tta_running=c.execute("SELECT worker,config FROM jobs WHERE status='running'").fetchall()
        tta_stages={}
        for name,condition,n in tta_rows:
            tta_stages.setdefault(name,Counter())[condition]=n
        tta_status=json.loads((tta/"launch_status.json").read_text()) if (tta/"launch_status.json").exists() else {}
        registration=json.loads((tta/"registration.json").read_text()) if (tta/"registration.json").exists() else {}
        planned=registration.get("main_gpus",registration.get("gpu_pair",[2,3]))
        gpu_label="·".join(map(str,planned))
        lines.extend(["",f"## 후속 TTA (본실험 GPU {gpu_label})", "| 실험 | 완료/계획 | 실행 | 대기 | 보류 |","|---|---:|---:|---:|---:|"])
        line("TTA smoke",tta_stages.get("filibuster_tta_recovery_smoke",{}),2)
        line("TTA main",tta_stages.get("filibuster_tta_recovery_main",{}),10)
        lines.append(f"- TTA 자동 감독 상태: {tta_status.get('phase','registered')}")
        for worker,conf in tta_running:
            j=json.loads(conf)
            lines.append(f"- {worker} · {j['model']} · {j['variant']} · seed {j['seed']}")
        lines.append("- ProofWriter 예약 28개, R32/R64, 대규모 SADA/GenerativeAdapter는 보류.")
    (ROOT/"live_status.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__=="__main__":
    report()
