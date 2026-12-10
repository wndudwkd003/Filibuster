"""Allocate finite GPU time to the previously specified primary panels.

Only pending jobs may be moved or deferred. Job ids/configs, completed records,
running workers, dependencies and caches are unchanged. Deferred rows remain
registered and can later be restored.
"""
import argparse
import json
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
TRACKS = {
    "disclosure": ROOT/"runs/restart_gpu23_20261125_174248/filibuster_confirmatory_4090",
    "reviewer": ROOT/"runs/reviewer_accept_gpu01_20261204/queue/filibuster_accept_main_4090",
}
DISCLOSURE = {"disclosure_early", "disclosure_late", "disclosure_sham"}


def core_priority(track, job):
    if job["dataset"] != "hiddenbench":
        return None
    if track == "disclosure":
        return 10*(job["seed"]-42) if job["variant"] in DISCLOSURE else None
    if job["mode"] == "debate" and job["variant"] == "default" and job["debate"]["max_rounds"] == 16:
        if job["context"] != "full_history":
            return 15 if job["seed"] == 42 else 30
        return 10 if job["seed"] == 42 else 20
    if job["mode"] == "interventions" and job["variant"] in {"factorial", "routing"}:
        return 10 if job["seed"] == 42 else 20
    return None


def read_jobs(conn, run):
    return [dict(row) for row in conn.execute("SELECT * FROM jobs WHERE experiment=? ORDER BY rowid",(run.name,))]


def outline(track, rows):
    return {row["id"]:core_priority(track,json.loads(row["config"])) for row in rows}


def review_status(track, rows):
    priorities=outline(track,rows)
    core=[r for r in rows if priorities[r["id"]] is not None]
    other=[r for r in rows if priorities[r["id"]] is None]
    return {"core":dict(Counter(r["status"] for r in core)),
            "deferred_scope":dict(Counter(r["status"] for r in other)),
            "core_total":len(core),"other_total":len(other),
            "core_complete":bool(core and all(r["status"]=="complete" for r in core))}


def schedule(track, run, directory, apply):
    directory.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(run.parent/"queue.sqlite",timeout=60) as conn:
        conn.row_factory=sqlite3.Row
        if apply:
            conn.execute("BEGIN IMMEDIATE")
        rows=read_jobs(conn,run)
        priorities=outline(track,rows)
        before=review_status(track,rows)
        if apply:
            backup=directory/f"{track}_before.json"
            if backup.exists():
                print(f"Already scheduled; inspect {backup} or restore explicitly.")
                return before
            backup.write_text(json.dumps({"experiment":run.name,"queue":str(run.parent/"queue.sqlite"),
                "timestamp":datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),"rows":rows},indent=2)+"\n")
            for row in rows:
                if row["status"]!="pending":
                    continue
                priority=priorities[row["id"]]
                if priority is None:
                    conn.execute("UPDATE jobs SET status='deferred' WHERE id=? AND status='pending'",(row["id"],))
                else:
                    conn.execute("UPDATE jobs SET priority=? WHERE id=? AND status='pending'",(priority,row["id"]))
        after=review_status(track,read_jobs(conn,run))
    return {"before":before,"after":after} if apply else before


def restore(track, run, directory):
    backup=json.loads((directory/f"{track}_before.json").read_text())
    with sqlite3.connect(run.parent/"queue.sqlite",timeout=60) as conn:
        conn.execute("BEGIN IMMEDIATE")
        for row in backup["rows"]:
            # Only a previously pending job is affected; never reset completed/running.
            if row["status"]=="pending":
                conn.execute("UPDATE jobs SET status='pending',priority=? WHERE id=? AND status IN ('pending','deferred')",
                             (row["priority"],row["id"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",type=Path,required=True)
    parser.add_argument("--apply",action="store_true")
    parser.add_argument("--restore",action="store_true")
    args=parser.parse_args()
    result={}
    for track,run in TRACKS.items():
        if args.restore:
            restore(track,run,args.record)
        result[track]=schedule(track,run,args.record,args.apply)
    (args.record/"core_status.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
