"""Observe spare GPUs and attach them to a running experiment after a joint idle interval."""

import argparse
import csv
import fcntl
import json
import os
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from time import monotonic, sleep
from zoneinfo import ZoneInfo

from .config import PROJECT
from .followup_runner import queue_snapshot, worker_owns_gpu
from .store import write_json


SPARES = (0, 1)
SAMPLE_SECONDS = 60
REPORT_SECONDS = 6 * 60 * 60
EXPAND_SECONDS = 2 * REPORT_SECONDS
KST = ZoneInfo("Asia/Seoul")


def gpu_usage():
    devices = ",".join(map(str, SPARES))
    base = ["nvidia-smi", "-i", devices, "--format=csv,noheader,nounits"]
    try:
        states = subprocess.run(base + ["--query-gpu=index,uuid,utilization.gpu,memory.used"],
                                capture_output=True, text=True, timeout=15)
        processes = subprocess.run(base + ["--query-compute-apps=gpu_uuid,pid"],
                                   capture_output=True, text=True, timeout=15)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if states.returncode or processes.returncode:
        return None
    rows = list(csv.reader(states.stdout.splitlines(), skipinitialspace=True))
    jobs = list(csv.reader(processes.stdout.splitlines(), skipinitialspace=True))
    if (any(len(row) != 4 or not all(row[col].isdigit() for col in (0, 2, 3)) for row in rows)
            or {int(row[0]) for row in rows} != set(SPARES)
            or any(len(row) != 2 or not row[1].isdigit() for row in jobs)):
        return None
    return {int(index): {"utilization_pct": int(utilization), "memory_mib": int(memory),
                         "compute_processes": sum(job[0] == uuid for job in jobs)}
            for index, uuid, utilization, memory in rows}


class IdleWindow:
    def __init__(self):
        self.last_sample = None
        self.idle_since = None

    def observe(self, now, usage):
        if self.last_sample is not None and now - self.last_sample > 2 * SAMPLE_SECONDS:
            self.idle_since = None
        self.last_sample = now
        if usage is None or any(gpu["utilization_pct"] or gpu["compute_processes"] for gpu in usage.values()):
            self.idle_since = None
            return 0
        if self.idle_since is None:
            self.idle_since = now
        return now - self.idle_since


def launch_spares(runs, data, experiment, gpu, log):
    devices = ",".join(map(str, SPARES))
    env = {**os.environ, **gpu["env"], "CUDA_VISIBLE_DEVICES": devices, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    command = [gpu["python"], str(PROJECT / "main.py"), "--runs-dir", str(runs), "--data-dir", str(data),
               "run", "--experiment", experiment, "--gpus", devices, "--no-report"]
    with log.open("ab") as output:
        return subprocess.Popen(command, cwd=PROJECT, env=env, stdin=subprocess.DEVNULL, stdout=output,
                                stderr=subprocess.STDOUT, start_new_session=True)


def monitor(runs, data, experiment, gpu, folder, required_idle_seconds=EXPAND_SECONDS):
    window = IdleWindow()
    launcher = None
    next_report = 0
    peaks = {}
    samples = 0
    unavailable = 0
    while True:
        jobs, paused = queue_snapshot(runs, experiment)
        active = any(job["status"] in ("running", "pending") for job in jobs)
        usage = gpu_usage()
        now = monotonic()
        stamp = datetime.now(KST)
        idle = window.observe(now, usage)
        event = None
        if usage is None:
            unavailable += 1
        else:
            samples += 1
            for device, metrics in usage.items():
                peak = peaks.setdefault(device, metrics.copy())
                for key, value in metrics.items():
                    peak[key] = max(peak[key], value)

        if (active and not paused and launcher is None and idle >= required_idle_seconds
                and any(job["status"] == "pending" for job in jobs)
                and not any(worker_owns_gpu(runs, device) for device in SPARES)):
            launcher = launch_spares(runs, data, experiment, gpu, folder / "gpu01-launch.log")
            event = "spares_launched"
        if not active:
            event = "experiment_inactive"
        if event or now >= next_report:
            launcher_exit = launcher.poll() if launcher else None
            eligible_at = stamp + timedelta(seconds=max(0, required_idle_seconds - idle))
            status = {
                "time_kst": stamp.isoformat(timespec="seconds"), "experiment": experiment,
                "state": event or ("expanded" if launcher and launcher_exit is None else
                                   "spare_launcher_exited" if launcher else "watching"),
                "initial_gpus": [2, 3], "spare_gpus": list(SPARES), "joint_idle_seconds": int(idle),
                "earliest_expansion_kst": (eligible_at.isoformat(timespec="seconds")
                                           if window.idle_since is not None and launcher is None else None),
                "sample_seconds": SAMPLE_SECONDS, "report_seconds": REPORT_SECONDS,
                "required_idle_seconds": required_idle_seconds,
                "usage": usage, "peak_since_last_report": peaks, "valid_samples": samples,
                "unavailable_samples": unavailable, "spare_launcher_pid": launcher.pid if launcher else None,
                "spare_launcher_exit": launcher_exit,
            }
            write_json(folder / "gpu_idle_status.json", status)
            with (folder / "gpu_idle_usage.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(status, ensure_ascii=False) + "\n")
            next_report = now + REPORT_SECONDS
            peaks, samples, unavailable = {}, 0, 0
        if not active:
            return
        sleep(SAMPLE_SECONDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("runs-dir", "data-dir", "runtime"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--idle-hours", type=int, default=EXPAND_SECONDS // 3600)
    args = parser.parse_args()
    if Path(args.experiment).name != args.experiment:
        parser.error("Use an existing experiment name.")
    if args.idle_hours <= 0:
        parser.error("Choose a positive idle interval in hours.")
    runs = args.runs_dir.resolve()
    folder = runs / args.experiment / "followup"
    gpu = json.loads(args.runtime.read_text(encoding="utf-8"))["gpu"]
    with (folder / "gpu_idle.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "This experiment already has a spare-GPU monitor.\n")
        monitor(runs, args.data_dir.resolve(), args.experiment, gpu, folder, args.idle_hours * 3600)


if __name__ == "__main__":
    main()
