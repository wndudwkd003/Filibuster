"""Prioritize the already registered full-history source panel for S1."""
import argparse
import json
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from reviewer_track.short_findings.register import MAIN


def is_source(job):
    return (job["dataset"]=="hiddenbench" and job["mode"]=="debate" and job["variant"]=="default"
            and job["context"]=="full_history" and job["debate"]["max_rounds"]==16)


def status():
    with sqlite3.connect((MAIN.parent/"queue.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as c:
        rows=[(s,json.loads(g),worker) for s,g,worker in c.execute(
            "SELECT status,config,worker FROM jobs WHERE experiment=?",(MAIN.name,))]
    return {"sources":dict(Counter(s for s,j,w in rows if is_source(j))),
            "other":dict(Counter(s for s,j,w in rows if not is_source(j))),
            "running":[{"worker":w,"model":j["model"],"seed":j["seed"],"variant":j["variant"],"context":j["context"]}
                       for s,j,w in rows if s=="running"]}


def apply(root):
    backup=root/"source_priority_before.json"
    if backup.exists():
        return status()
    with sqlite3.connect(MAIN.parent/"queue.sqlite",timeout=60) as conn:
        conn.row_factory=sqlite3.Row
        conn.execute("BEGIN IMMEDIATE")
        rows=[dict(row) for row in conn.execute("SELECT * FROM jobs WHERE experiment=?",(MAIN.name,))]
        if sum(is_source(json.loads(r["config"])) for r in rows)!=20:
            raise ValueError("Expected 20 already registered sources")
        backup.write_text(json.dumps({"queue":str(MAIN.parent/"queue.sqlite"),"time_kst":datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
                                      "jobs":rows},indent=2)+"\n")
        for row in rows:
            if row["status"]!="pending":
                continue
            if is_source(json.loads(row["config"])):
                conn.execute("UPDATE jobs SET priority=0 WHERE id=? AND status='pending'",(row["id"],))
            else:
                conn.execute("UPDATE jobs SET status='deferred' WHERE id=? AND status='pending'",(row["id"],))
    result=status()
    (root/"source_priority_status.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def restore(root):
    backup=json.loads((root/"source_priority_before.json").read_text())
    with sqlite3.connect(MAIN.parent/"queue.sqlite",timeout=60) as conn:
        conn.execute("BEGIN IMMEDIATE")
        for row in backup["jobs"]:
            if row["status"]=="pending":
                conn.execute("UPDATE jobs SET priority=?,status='pending' WHERE id=? AND status IN ('pending','deferred')",
                             (row["priority"],row["id"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--apply",action="store_true")
    parser.add_argument("--restore",action="store_true")
    args=parser.parse_args()
    if args.restore:
        restore(args.root)
    print(json.dumps(apply(args.root) if args.apply else status(),indent=2))
