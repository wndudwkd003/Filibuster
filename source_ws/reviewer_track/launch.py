"""Run the isolated validation experiment, then the held-out experiment and analyses."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo

from filibuster.store import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir",type=Path,required=True)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--runtime",type=Path,required=True)
    args=parser.parse_args()
    work=Path(__file__).resolve().parent
    root=args.runs_dir.resolve()
    environment=json.loads(args.runtime.read_text())

    def state(phase, **extra):
        write_json(root/"launch_status.json", {"time_kst":datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
                     "gpus":[0,1],"phase":phase,**extra})

    def call(kind,*arguments):
        setup=environment[kind]
        env={**os.environ,**setup["env"],"CUDA_VISIBLE_DEVICES":"0,1" if kind=="gpu" else "",
             "CUDA_DEVICE_ORDER":"PCI_BUS_ID","PYTHONDONTWRITEBYTECODE":"1"}
        cmd=[setup["python"],str(work/"main.py"),"--runs-dir",str(root),"--data-dir",str(args.data_dir.resolve()),*arguments]
        return subprocess.run(cmd,cwd=work,env=env).returncode

    for name,plan in (("filibuster_accept_smoke_4090","smoke_plan.yaml"),("filibuster_accept_main_4090","plan.yaml")):
        state("registering",experiment=name)
        if call("cpu","queue","add","--plan",str(work/plan)):
            state("registration_failed",experiment=name)
            return 1
    for name in ("filibuster_accept_smoke_4090","filibuster_accept_main_4090"):
        state("running",experiment=name)
        if call("gpu","run","--experiment",name,"--gpus","0,1"):
            state("worker_failed_or_paused",experiment=name)
            return 1
        if name.endswith("smoke_4090"):
            state("smoke_complete",experiment=name)
            continue
        state("analyzing",experiment=name)
        if call("cpu","analyze","--experiment",name):
            state("analysis_failed",experiment=name)
            return 1
        if name.endswith("main_4090"):
            setup=environment["cpu"]
            env={**os.environ,**setup["env"],"CUDA_VISIBLE_DEVICES":"","PYTHONDONTWRITEBYTECODE":"1"}
            if subprocess.run([setup["python"],str(work/"review_analysis.py"),"--run",str(root/name)],cwd=work,env=env).returncode:
                state("review_analysis_failed",experiment=name)
                return 1
    state("complete")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
