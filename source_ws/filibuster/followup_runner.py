"""Continue a completed, reviewed experiment in the same workspace queue."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from .config import EXPERIMENT_GPUS, PROJECT, SUPPORTED_EXPERIMENT_GPUS, read_plan
from .store import write_json


RECOVERABLE_ERRORS = ("cuda out of memory", "cuda error: out of memory", "exited with status 137", "exited with status -9",
                      "database is locked", "resource temporarily unavailable")


def queue_snapshot(root, name):
    database = root / "queue.sqlite"
    if not database.is_file():
        return [], False
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True, timeout=30)) as connection:
        connection.row_factory = sqlite3.Row
        jobs = connection.execute(
            "SELECT id,status,attempts,error FROM jobs WHERE experiment=? ORDER BY id", (name,),
        ).fetchall()
        paused = connection.execute("SELECT value FROM settings WHERE name='paused'").fetchone()
    return jobs, bool(paused and paused["value"] == "1")


def worker_owns_gpu(root, gpu):
    path = root / "locks" / f"gpu-{gpu}.lock"
    if not path.is_file():
        return False
    with path.open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def coordinator_alive(path, root):
    if path is None or not path.is_file():
        return False
    pid = path.read_text(encoding="utf-8").strip()
    if not pid.isdecimal() or int(pid) == os.getpid():
        return False
    try:
        arguments = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError):
        return False
    return os.fsencode(root) in arguments and any(b"filibuster" in argument for argument in arguments)


def analysis_ready(folder, total):
    path = folder / "analysis" / "manifest.json"
    if not path.is_file() or not (folder / "review.md").is_file():
        return False
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return summary.get("status") == "ready" and summary.get("coverage") == {
        "scope": "complete", "jobs": {"complete": total},
    }


def recoverable(jobs, folder=None):
    failed = [job for job in jobs if job["status"] == "failed"]
    for job in failed:
        if job["attempts"] != 1:
            return False
        detail = job["error"] or ""
        if folder and "model worker exited" in detail.lower():
            for log in (folder / "logs").glob(f"*-{job['id']}.error.log"):
                detail += "\n" + log.read_text(encoding="utf-8", errors="replace")
        if not any(reason in detail.lower() for reason in RECOVERABLE_ERRORS):
            return False
    return bool(failed)


class FollowupRunner:
    def __init__(self, runs, data, pilot, runtime, interval, coordinator_file):
        self.runs = runs
        self.data = data
        self.pilot = pilot
        self.runtime = runtime
        self.gpus = runtime.get("gpus", list(EXPERIMENT_GPUS))
        if not self.gpus or len(set(self.gpus)) != len(self.gpus) or not set(self.gpus).issubset(SUPPORTED_EXPERIMENT_GPUS):
            raise SystemExit("Choose a unique, nonempty selection of physical GPUs from 0 through 3.")
        self.gpu_selection = ",".join(map(str, self.gpus))
        self.interval = interval
        self.coordinator_file = coordinator_file
        self.folder = runs / pilot / "followup"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.last_status = None

    def record(self, name, state, **details):
        status = {"experiment": name, "state": state, **details}
        if self.last_status == status:
            return
        self.last_status = status
        status = {"time_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"), **status}
        write_json(self.folder / "status.json", status)
        with (self.folder / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(status, ensure_ascii=False) + "\n")

    def command(self, kind, *arguments):
        options = self.runtime[kind]
        env = {**os.environ, **options.get("env", {})}
        if kind == "gpu":
            env["CUDA_VISIBLE_DEVICES"] = self.gpu_selection
        command = [options["python"], str(PROJECT / "main.py"), "--runs-dir", str(self.runs),
                   "--data-dir", str(self.data), *map(str, arguments)]
        with (self.folder / "commands.log").open("a", encoding="utf-8") as handle:
            handle.write(f"\n$ {' '.join(command)}\n")
            handle.flush()
            return subprocess.run(command, cwd=PROJECT, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode

    def stage(self, name, existing=False):
        previous_attempt = None
        while True:
            jobs, paused = queue_snapshot(self.runs, name)
            counts = dict(Counter(job["status"] for job in jobs))
            if not jobs:
                self.record(name, "unregistered")
                return False
            if (existing and coordinator_alive(self.coordinator_file, self.runs)
                    or any(worker_owns_gpu(self.runs, gpu) for gpu in SUPPORTED_EXPERIMENT_GPUS)):
                self.record(name, "waiting_for_active_run", jobs=counts)
                time.sleep(self.interval)
                continue
            if counts.get("complete") == len(jobs):
                if not analysis_ready(self.runs / name, len(jobs)):
                    self.record(name, "analyzing", jobs=counts)
                    if (self.command("cpu", "analyze", "--experiment", name)
                            or not analysis_ready(self.runs / name, len(jobs))):
                        self.record(name, "analysis_incomplete", jobs=counts)
                        return False
                self.record(name, "analyzed", jobs=counts)
                return True
            if paused:
                self.record(name, "queue_paused", jobs=counts)
                time.sleep(self.interval)
                continue
            if counts.get("pending") or counts.get("running"):
                signature = tuple((job["id"], job["status"], job["attempts"]) for job in jobs)
                if signature != previous_attempt:
                    previous_attempt = signature
                    self.record(name, "running", gpus=self.gpus, jobs=counts)
                    self.command("gpu", "run", "--experiment", name, "--gpus", self.gpu_selection)
                    continue
            elif recoverable(jobs, self.runs / name):
                self.record(name, "retrying_transient_failure", jobs=counts)
                if not self.command("cpu", "queue", "retry", "--experiment", name):
                    continue
            errors = [{key: job[key] for key in ("id", "status", "attempts", "error")}
                      for job in jobs if job["status"] in ("failed", "blocked", "running")]
            self.record(name, "run_blocked", jobs=counts, errors=errors,
                        details_log=str(self.folder / "commands.log"))
            return False

    def register(self, path, profile=None):
        name = read_plan(path)["experiment"]
        arguments = ("--generation-profile", profile) if profile else ()
        self.record(name, "registering", plan=str(path))
        if self.command("cpu", "queue", "add", "--plan", path, *arguments):
            self.record(name, "registration_blocked", plan=str(path), details_log=str(self.folder / "commands.log"))
            return None
        return name

    def workflow(self):
        if not self.stage(self.pilot, existing=True):
            return False
        from .followup import review_and_plan

        handoff = self.folder / "decision.json"
        if handoff.is_file():
            decision = json.loads(handoff.read_text(encoding="utf-8"))
        else:
            self.record(self.pilot, "reviewing")
            decision = review_and_plan(self.runs / self.pilot, self.data)
            selected_paths = ("plan_path", "calibration_plan_path", "report_path")
            decision = {key: str(decision[key]) if decision.get(key) else None for key in selected_paths}
            write_json(handoff, decision)
        if not decision["plan_path"]:
            self.record(self.pilot, "review_complete_no_runnable_plan", report=decision.get("report_path"))
            return False
        profile = None
        plan = Path(decision["plan_path"])
        if decision.get("calibration_plan_path"):
            name = self.register(Path(decision["calibration_plan_path"]))
            if not name or not self.stage(name):
                return False
            profile = self.runs / name / "generation_profile.json"
            if self.command("cpu", "generation-profile", "--experiment", name) or not profile.is_file():
                self.record(name, "generation_profile_blocked", details_log=str(self.folder / "commands.log"))
                return False
            self.record(name, "qualifying_plan", profile=str(profile))
            from .followup import qualify_plan

            qualified = qualify_plan(plan, profile, self.data)
            if not qualified:
                self.record(name, "no_calibrated_full_plan", profile=str(profile), report=decision.get("report_path"))
                return False
            plan = Path(qualified)
        name = self.register(plan, profile)
        if not name or not self.stage(name):
            return False
        self.record(name, "complete", review=str(self.runs / name / "review.md"))
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("runs-dir", "data-dir", "runtime"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--pilot", required=True)
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--coordinator-pid-file", type=Path)
    args = parser.parse_args()
    if args.interval < 1 or Path(args.pilot).name != args.pilot:
        parser.error("Choose a positive polling interval and a queue experiment name.")
    root = args.runs_dir.resolve()
    settings = json.loads(args.runtime.read_text(encoding="utf-8"))
    coordinator_file = args.coordinator_pid_file or (root / "coordinator.pid")
    runner = FollowupRunner(root, args.data_dir.resolve(), args.pilot, settings, args.interval, coordinator_file)
    with (runner.folder / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "A follow-up supervisor is already running for this experiment.\n")
        sys.exit(not runner.workflow())


if __name__ == "__main__":
    main()
