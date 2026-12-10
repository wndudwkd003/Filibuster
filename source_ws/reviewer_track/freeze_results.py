"""Take read-only snapshots of completed jobs from independent live queues.

Run directories remain read-only by convention: job links refer to completed
immutable artifacts. Copy the small queue DB with SQLite's consistent backup.
"""
import argparse
import json
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path


def freeze(output, runs):
    output.mkdir(parents=True)
    inventory=[]
    for label,run in runs.items():
        run=run.resolve()
        snapshot=output/label/run.name
        snapshot.mkdir(parents=True)
        with sqlite3.connect((run.parent/"queue.sqlite").as_uri()+"?mode=ro",uri=True) as src, \
             sqlite3.connect(snapshot.parent/"queue.sqlite") as dst:
            src.backup(dst)
            rows=dst.execute("SELECT id,status,config FROM jobs WHERE experiment=?",(run.name,)).fetchall()
        for name in ("config.json","models.json","manifest.json"):
            shutil.copy2(run/name,snapshot/name)
        (snapshot/"jobs").mkdir()
        for job,status,config in rows:
            c=json.loads(config)
            inventory.append(dict(track=label,job_id=job,status=status,
                                  **{key:c.get(key) for key in ("model","dataset","seed","context","variant","stage","mode")},
                                  rounds=c["debate"]["max_rounds"]))
            if status=="complete":
                (snapshot/"jobs"/job).symlink_to(run/"jobs"/job,target_is_directory=True)
    metadata={"time_kst":datetime.now(timezone(timedelta(hours=9))).isoformat(),"inventory":inventory}
    (output/"snapshot.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--confirmatory",type=Path,required=True)
    parser.add_argument("--reviewer",type=Path,required=True)
    args=parser.parse_args()
    freeze(args.output,{"confirmatory":args.confirmatory,"reviewer":args.reviewer})
