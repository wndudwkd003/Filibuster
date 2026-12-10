import hashlib
import json
import traceback
from contextlib import closing, nullcontext
from pathlib import Path
from time import perf_counter

from .backend import make_backend
from .baselines import run_baselines
from .benchmark import run_smoke
from .config import PARAMETRIC_METHODS
from .data import assign_agents, load_samples
from .engine import Experiment
from .queue import claim, connect, finish, json_file, paused, runtime_for
from .schema import stable_id
from .store import CachedBackend, RunStore, environment, write_json


def load_job_samples(data, run, job):
    dataset, split = job["dataset"], job["split"]
    path = data / dataset / f"{split}.jsonl"
    manifest = json_file(run / "manifest.json")[dataset]["splits"][split]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != manifest["sha256"]:
        raise ValueError(f"Prepared {dataset}/{split} changed after {job['experiment']} was queued.")
    samples = load_samples(data, dataset, split)
    count = job.get("sample_limit")
    if count is not None:
        samples = sorted(samples, key=lambda item: stable_id(job["sampling"]["seed"], dataset, item.id))[:count]
    return [assign_agents(sample, job["debate"]["num_agents"]) for sample in samples]


def run_job(run, data, job, backend, runtime, model, stopping):
    path = run / "jobs" / job["job_id"]
    audit = getattr(backend.backend, "template_audit", None)
    write_json(path / "config.json", {
        **job, "runtime": runtime, "model_config": model,
        "chat_template": audit(job["generation"].get("thinking", False)) if audit else None,
    })
    mode = job["mode"]
    if mode == "smoke":
        return run_smoke(path, backend, job, runtime, model)
    samples = load_job_samples(data, run, job)
    write_json(path / "manifest.json", {
        "item_ids": [sample.id for sample in samples], "model_revision": model["revision"],
        "dataset": job["dataset"], "split": job["split"], "seed": job["seed"],
    })
    started = perf_counter()
    adaptation = nullcontext()
    settings = job.get("adaptation", {})
    method = settings.get("method")
    if method in PARAMETRIC_METHODS and runtime["backend"] != "transformers":
        raise ValueError("Parametric memory requires the Transformers backend.")
    if method == "lora_ttt":
        from .adaptation import LoRATTT

        adaptation = closing(LoRATTT(backend, path, settings, job["model"]))
    elif method in PARAMETRIC_METHODS:
        from .parametric import GeneratedMemory

        adaptation = closing(GeneratedMemory(backend, path, settings, job["model"], model, runtime))
    with closing(RunStore(path)) as store, adaptation as learner:
        experiment = Experiment(job, samples, backend, store, stopping, learner)
        if mode == "debate":
            completed = experiment.debate() and experiment.observe(store) and experiment.branch(store)
        else:
            source_experiment = job.get("source_experiment", job["experiment"])
            source_path = run.parent / source_experiment / "jobs" / job["source_job"]
            with closing(RunStore(source_path)) as source:
                if mode == "offline":
                    completed = experiment.observe(source, offline=True)
                elif mode == "interventions":
                    completed = experiment.branch(source)
                elif mode == "baselines":
                    completed = run_baselines(experiment, source)
                else:
                    raise ValueError(f"Unknown experiment mode: {mode}")
        experiment.export()
    write_json(path / "execution.json", {
        "complete": completed, "invocation_seconds": perf_counter() - started,
        "model_session": backend.backend.stats(), "environment": environment(),
    })
    return completed


def session(root: Path, data: Path, job_id: str, worker_label: str, experiment: str | None):
    with closing(connect(root)) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        first = json.loads(row["config"])
        runtime = runtime_for(first, worker_label)
        model = json_file(root / first["experiment"] / "models.json")[first["model"]]
        versions = environment()["packages"]
        inference = {key: runtime.get(key) for key in (
            "backend", "max_model_len", "tensor_parallel_size", "logprobs", "vllm", "transformers", "quantization",
        )}
        namespace = stable_id(model, inference, {key: versions[key] for key in ("torch", "vllm", "transformers")})
        backend = make_backend(first["model"], model, runtime)
        measured_devices = runtime.get("profile_devices", [])
        if measured_devices:
            current = sorted(device["gpu_name"] for device in backend.stats().get("gpu_memory", []) if device.get("gpu_name"))
            if current and current != sorted(measured_devices):
                raise RuntimeError(f"Batch profile measured on {measured_devices}; detected {current}.")
        with closing(CachedBackend(backend, root / "cache/generations.sqlite", namespace, runtime["request_batch"], runtime)) as cached:
            while row:
                job = json.loads(row["config"])
                run = root / job["experiment"]
                try:
                    completed = run_job(run, data, job, cached, runtime, model, lambda: paused(conn))
                except Exception as error:
                    message = traceback.format_exc()
                    log_path = run / "jobs" / job["job_id"] / "logs"
                    log_path.mkdir(parents=True, exist_ok=True)
                    with (log_path / "worker.log").open("a", encoding="utf-8") as handle:
                        handle.write(message)
                    finish(conn, row["id"], "failed", f"{type(error).__name__}: {error}")
                    # Restart the model process after an inference error to release worker allocations.
                    return
                finish(conn, row["id"], "complete" if completed else "pending")
                if not completed:
                    return
                row = claim(conn, worker_label, experiment, row["backend_key"])
