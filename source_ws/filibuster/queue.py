import fcntl
import importlib.util
import json
import os
import sqlite3
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, closing
from hashlib import file_digest
from pathlib import Path

from .config import PARAMETRIC_METHODS, PROJECT, SUPPORTED_EXPERIMENT_GPUS, merge, planned_jobs
from .schema import stable_id
from .store import environment, open_db, write_json


def connect(root):
    conn = open_db(root / "queue.sqlite")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, experiment TEXT NOT NULL, priority INTEGER NOT NULL,
            worker TEXT, status TEXT NOT NULL DEFAULT 'pending',
            dependency TEXT, backend_key TEXT NOT NULL, config TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0, updated REAL, error TEXT
        );
        CREATE INDEX IF NOT EXISTS jobs_schedule ON jobs (experiment, status, priority, backend_key);
        CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value TEXT);
        INSERT OR IGNORE INTO settings VALUES ('paused', '0');
    """)
    return conn


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepared_manifest(data, jobs):
    splits = sorted({(job["dataset"], job["split"]) for job in jobs if job["mode"] != "smoke"})
    manifest = {}
    for dataset, split in splits:
        folder = data / dataset
        path = folder / "manifest.json"
        if not path.is_file():
            raise SystemExit(f"Prepare {dataset} under {data}: missing {path}.")
        if dataset not in manifest:
            manifest[dataset] = json_file(path)
        frozen = manifest[dataset].get("splits", {}).get(split)
        samples = folder / f"{split}.jsonl"
        if not frozen or not frozen.get("sha256") or not samples.is_file():
            raise SystemExit(f"Prepare {dataset}/{split} under {data}: missing split file or frozen checksum.")
        with samples.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != frozen["sha256"]:
            raise SystemExit(f"Prepared {dataset}/{split} at {samples} does not match its frozen checksum.")
    return manifest


def enqueue(root, data, plan):
    plan = json.loads(json.dumps(plan))
    experiment = plan["experiment"]
    if Path(experiment).name != experiment or experiment in ("", ".", ".."):
        raise SystemExit("Use a simple experiment name.")
    models = json_file(PROJECT / "configs/models.json")
    for stage in plan.get("stages", [plan]):
        settings = merge(plan.get("adaptation", {}), stage.get("adaptation", {}))
        method = settings.get("method")
        if method not in PARAMETRIC_METHODS or method == "lora_ttt":
            continue
        path = (PROJECT / settings.get("weights", "")).resolve()
        manifest_path = path.with_suffix(".json")
        if not path.is_file() or not manifest_path.is_file():
            raise SystemExit(f"Train {method} weights before queuing {stage.get('name', experiment)}: {path}.")
        manifest = json_file(manifest_path)
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        with manifest_path.open("rb") as stream:
            manifest_digest = file_digest(stream, "sha256").hexdigest()
        aliases = stage.get("models", plan["models"])
        if (aliases != [manifest["model"]] or models[aliases[0]]["revision"] != manifest["revision"]
                or digest != manifest["weights_sha256"] or method != manifest["method"]):
            raise SystemExit(f"{path} does not match the generated-memory stage and pinned backbone.")
        stage["adaptation"] = {**settings, "weights": str(path), "weights_sha256": digest, "manifest_sha256": manifest_digest}
    jobs = planned_jobs(plan)
    aliases = {job["model"] for job in jobs}
    models = {alias: models[alias] for alias in sorted(aliases)}
    run = root / experiment
    manifest = prepared_manifest(data, jobs)
    out = {"config.json": plan, "models.json": models, "manifest.json": manifest}
    with closing(connect(root)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        job_ids = {job["job_id"] for job in jobs}
        for dependency in {job.get("source_job") for job in jobs} - {None} - job_ids:
            if not conn.execute("SELECT 1 FROM jobs WHERE id=?", (dependency,)).fetchone():
                raise SystemExit(f"Source debate {dependency} is missing from the queue.")
        for name, content in out.items():
            path = run / name
            if path.exists() and json_file(path) != content:
                raise SystemExit(f"{path} differs from the queued version. Use a new experiment name.")
            if not path.exists():
                write_json(path, content)
        if not (run / "environment.json").exists():
            write_json(run / "environment.json", environment())
        conn.executemany(
            """INSERT OR IGNORE INTO jobs(id, experiment, priority, dependency, backend_key, config, updated)
               VALUES (?,?,?,?,?,?,?)""",
            [
                (
                    job["job_id"], experiment, job["priority"], job.get("source_job"),
                    stable_id(job["model"], models[job["model"]], model_runtime(job)), json.dumps(job), time.time(),
                )
                for job in jobs
            ],
        )
    return len(jobs)


def paused(conn):
    return conn.execute("SELECT value FROM settings WHERE name='paused'").fetchone()[0] == "1"


def set_pause(root, value):
    with closing(connect(root)) as conn, conn:
        conn.execute("UPDATE settings SET value=? WHERE name='paused'", ("1" if value else "0",))


def statuses(root, experiment=None):
    with closing(connect(root)) as conn:
        return [dict(row) for row in conn.execute("""
            SELECT experiment,priority,status,count(*) AS jobs
            FROM jobs WHERE (? IS NULL OR experiment=?)
            GROUP BY experiment,priority,status ORDER BY experiment,priority,status
        """, (experiment, experiment))]


def errors(root, experiment=None):
    with closing(connect(root)) as conn:
        return [dict(row) for row in conn.execute("""
            SELECT experiment,id,status,attempts,error FROM jobs
            WHERE status IN ('failed', 'blocked') AND (? IS NULL OR experiment=?)
            ORDER BY updated DESC
        """, (experiment, experiment))]


def retry(root, experiment=None):
    with closing(connect(root)) as conn, conn:
        return conn.execute("""
            UPDATE jobs SET status='pending', worker=NULL, error=NULL, updated=?
            WHERE status IN ('failed','blocked') AND (? IS NULL OR experiment=?)
        """, (time.time(), experiment, experiment)).rowcount


def claim(conn, worker, experiment, key=None, models=None):
    model_filter = json.dumps(models) if models is not None else None
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        if paused(conn):
            return None
        conn.execute("""
            UPDATE jobs SET status='blocked', error='Source debate failed', updated=?
            WHERE status='pending' AND dependency IN (SELECT id FROM jobs WHERE status IN ('failed','blocked'))
        """, (time.time(),))
        row = conn.execute("""
            SELECT j.* FROM jobs j
            WHERE j.status='pending'
            AND (? IS NULL OR j.experiment=?)
            AND (? IS NULL OR j.backend_key=?)
            AND (? IS NULL OR json_extract(j.config, '$.model') IN (SELECT value FROM json_each(?)))
            AND (j.dependency IS NULL OR EXISTS (
                SELECT 1 FROM jobs source WHERE source.id=j.dependency AND source.status='complete'
            ))
            AND NOT EXISTS (
                SELECT 1 FROM jobs earlier WHERE earlier.experiment=j.experiment AND earlier.priority<j.priority
                AND earlier.status IN ('pending','running')
            )
            ORDER BY j.priority, j.backend_key, j.rowid LIMIT 1
        """, (experiment, experiment, key, key, model_filter, model_filter)).fetchone()
        if row:
            conn.execute(
                "UPDATE jobs SET status='running',worker=?,attempts=attempts+1,updated=? WHERE id=?",
                (worker, time.time(), row["id"]),
            )
        return row


def finish(conn, job_id, status, error=None):
    with conn:
        conn.execute("UPDATE jobs SET status=?,error=?,updated=? WHERE id=?", (status, error, time.time(), job_id))


def active(conn, experiment):
    return conn.execute("""
        SELECT count(*) FROM jobs WHERE status IN ('pending','running') AND (? IS NULL OR experiment=?)
    """, (experiment, experiment)).fetchone()[0]


def cli_command(root, data, *arguments):
    return [sys.executable, str(PROJECT / "main.py"), "--runs-dir", str(root), "--data-dir", str(data), *arguments]


def worker(root, data, devices, experiment):
    label = "gpu-" + devices.replace(",", "-")
    allowed = os.environ.get("FILIBUSTER_MODELS_" + devices.replace(",", "_"))
    models = [model.strip() for model in allowed.split(",") if model.strip()] if allowed is not None else None
    lock_dir = root / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    device_ids = sorted(devices.split(","))
    with closing(connect(root)) as conn, ExitStack() as locks:
        for device in device_ids:
            lock = locks.enter_context((lock_dir / f"gpu-{device}.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"GPU slot {device} is already assigned to a worker.", flush=True)
                return
        with conn:
            conn.execute(
                "UPDATE jobs SET status='pending',error='Resumed after interruption' WHERE status='running' AND worker=?",
                (label,),
            )
        while active(conn, experiment):
            row = claim(conn, label, experiment, models=models)
            if row is None:
                if not paused(conn) and not conn.execute(
                    "SELECT 1 FROM jobs WHERE status='running' AND (? IS NULL OR experiment=?)", (experiment, experiment),
                ).fetchone():
                    return
                time.sleep(2)
                continue
            options = ["_session", "--job", row["id"], "--worker", label]
            if experiment:
                options.extend(["--experiment", experiment])
            env = {
                **os.environ, "CUDA_VISIBLE_DEVICES": devices, "VLLM_LOGGING_LEVEL": "WARNING",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TQDM_DISABLE": "1", "TRANSFORMERS_VERBOSITY": "error",
            }
            # The child owns a model's GPU allocations. Exiting releases its entire CUDA context.
            with tempfile.TemporaryFile() as log:
                result = subprocess.run(cli_command(root, data, *options), env=env, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    log.seek(max(0, log.tell() - 8192))
                    diagnostic = log.read().decode(errors="replace")
            if result.returncode:
                logs = root / row["experiment"] / "logs"
                logs.mkdir(parents=True, exist_ok=True)
                (logs / f"{label}-{row['id']}.error.log").write_text(diagnostic, encoding="utf-8")
                with conn:
                    conn.execute("""
                        UPDATE jobs SET status='failed',error=?,updated=? WHERE status='running' AND worker=?
                    """, (f"Model worker exited with status {result.returncode}", time.time(), label))


def check_vllm_host(resources):
    if resources["backend"] != "vllm":
        return
    nvidia = shutil.which("nvidia-smi")
    result = subprocess.run(
        [nvidia, "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True,
    ) if nvidia else None
    if not result or result.returncode or not result.stdout.strip():
        raise SystemExit("vLLM GPU preflight failed: no NVIDIA device is visible to this process.")
    driver = result.stdout.splitlines()[0].strip()
    minimum = resources.get("vllm_min_driver_major", 580)
    if driver.split(".")[0].isdecimal() and int(driver.split(".")[0]) < minimum:
        raise SystemExit(f"vLLM GPU preflight failed: driver {driver}; the pinned CUDA wheel requires branch {minimum} or newer.")
    if importlib.util.find_spec("vllm") is None:
        raise SystemExit("vLLM is missing from this Python environment. Install the project gpu extra.")


def selected_devices(configured, override, inherited):
    requested = [str(device).strip() for device in (override.split(",") if override is not None else configured)]
    if not requested or any(device in ("", "-1") for device in requested):
        raise SystemExit("Select one or more GPU device IDs.")
    devices = requested
    if inherited is not None:
        visible = [device.strip() for device in inherited.split(",")]
        if any(device in ("", "-1") for device in visible):
            raise SystemExit("CUDA_VISIBLE_DEVICES leaves no usable GPU selection for this launch.")
        if not all(device in visible for device in requested):
            # Older plans can use positions within a launcher-provided mask.
            if override is not None or not all(device.isdecimal() and int(device) < len(visible) for device in requested):
                raise SystemExit(f"Requested GPUs {','.join(requested)} are outside CUDA_VISIBLE_DEVICES={inherited}.")
            devices = [visible[int(device)] for device in requested]
    if len(set(devices)) != len(devices):
        raise SystemExit("Select each GPU device only once.")
    return devices


def start(root, data, experiment=None, override=None, *, report=True):
    from .reporting import write_report

    launched = set()
    with closing(connect(root)) as conn:
        while True:
            rows = conn.execute("""
                SELECT experiment, min(rowid) AS first FROM jobs
                WHERE status IN ('pending','running') AND (? IS NULL OR experiment=?)
                GROUP BY experiment ORDER BY first
            """, (experiment, experiment))
            selected = next((row["experiment"] for row in rows if row["experiment"] not in launched), None)
            if selected is None:
                return
            launched.add(selected)
            run = root / selected
            resources = json_file(run / "config.json")["resources"]
            blocker = run / "launch_blocker.txt"
            try:
                check_vllm_host(resources)
                devices = selected_devices(resources["available_gpus"], override, os.environ.get("CUDA_VISIBLE_DEVICES"))
                if resources["backend"] != "mock" and not set(devices).issubset(map(str, SUPPORTED_EXPERIMENT_GPUS)):
                    raise SystemExit("Choose physical GPUs from 0 through 3.")
            except SystemExit as error:
                if report:
                    blocker.write_text(f"{error}\n", encoding="utf-8")
                    write_report(root, selected)
                raise
            if report:
                blocker.unlink(missing_ok=True)
            gpu_groups = [",".join(devices)] if resources["execution_mode"] == "tensor_parallel" else devices
            processes = [subprocess.Popen(cli_command(
                root, data, "_worker", "--gpus", group, "--experiment", selected,
            )) for group in gpu_groups]
            if report:
                write_report(root, selected)
            while any(process.poll() is None for process in processes):
                time.sleep(5)
                if report:
                    write_report(root, selected)


def model_runtime(job):
    resources = job["resources"]
    device_profile = resources.get("profile_devices", {}).get(job["model"], [])
    model_defaults = resources.get("model_overrides", {}).get(job["model"], {})
    runtime = merge(resources, model_defaults)
    runtime = merge(runtime, job.get("resource_overrides", {}))
    runtime.pop("model_overrides", None)
    if job.get("adaptation", {}).get("method") in PARAMETRIC_METHODS:
        runtime["adaptation_session"] = True
    runtime["profile_devices"] = device_profile
    return runtime


def runtime_for(job, label):
    runtime = model_runtime(job)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", label.removeprefix("gpu-"))
    runtime = merge(runtime, runtime.get("gpu_overrides", {}).get(gpu, {}))
    if runtime["execution_mode"] == "tensor_parallel":
        runtime["tensor_parallel_size"] = len(gpu.split(","))
    return runtime
