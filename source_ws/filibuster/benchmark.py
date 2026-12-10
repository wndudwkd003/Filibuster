"""Run an uncached model smoke test and measure throughput at several prompt lengths."""

from dataclasses import asdict, replace
from math import ceil
from statistics import median
from time import perf_counter

from .evaluation import score
from .prompts import make_request
from .schema import Sample, parse_turn, seed_for
from .store import write_json


SMOKE_SAMPLE = Sample(
    "smoke", "proofwriter", "Fact: Bob is young. Rule: If Bob is young then Bob is kind. "
    "Given these facts and rules, is the statement 'Bob is kind' true or false?", ["true"],
)
PHASE_BANDS = {
    "initial": 512, "baselines": 512, "summary": 4096, "debate_bounded": 8192,
    "probe": 8192, "interventions_bounded": 8192,
    "debate_full": 32768, "interventions_full": 32768, "probe_full": 32768,
    "debate_full_64": 65536, "interventions_full_64": 65536, "probe_full_64": 65536,
}


def length_band(input_tokens: int) -> str:
    if input_tokens <= 8192:
        return "bounded"
    return "full" if input_tokens <= 32768 else "full_64"


def smoke_request(backend, request, target, identifier):
    label = f"Synthetic context example {identifier}.\n"
    pattern = " The archive contains unrelated numbered examples and neutral records."
    desired = max(0, target - backend.count(request) - 24)
    copies = ceil(desired / max(1, backend.count_text(pattern)))
    padding = backend.clip(pattern * copies, desired)
    return replace(request, prompt=f"{label}{padding}\n\n{request.prompt}", seed=seed_for(identifier))


def smoke_check(backend, job, runtime):
    ordinary = make_request(SMOKE_SAMPLE, 0, 0, job)
    checks = [("short_json", ordinary)]
    for target in runtime.get("smoke_input_tokens", [8192, 32768, 65536, 122880]):
        if target + ordinary.max_tokens < backend.max_model_len:
            checks.append((f"context_{target}", smoke_request(backend, ordinary, target, target)))
    rows = []
    for name, request in checks:
        generation = backend.generate([request], use_cache=False)[0]
        parsed = parse_turn(0, 0, generation)
        mock = runtime["backend"] == "mock"
        correct = None if mock else score(SMOKE_SAMPLE, parsed.answer)["correct"]
        rows.append({
            "check": name, "passed": parsed.parsed and bool(parsed.answer) and (mock or correct),
            "correct": correct, **asdict(parsed),
        })
    return rows


def benchmark_batches(backend, job, runtime, progress=None):
    tuning = runtime.get("smoke_benchmark", {})
    if not tuning.get("enabled", True):
        return [], {}
    repeats = tuning.get("repetitions", 2)
    output_tokens = tuning.get("output_tokens", 96)
    capacity = backend.backend.capacity()
    sequence_limit = capacity.get("max_num_active_seqs") or capacity.get("max_num_seqs") or runtime.get("max_num_seqs", 64)
    ordinary = replace(
        make_request(SMOKE_SAMPLE, 0, 0, job),
        prompt="Write 30 short, numbered observations about neutral archival records in plain English.",
        max_tokens=output_tokens,
    )
    scenarios = tuning.get("scenarios", {
        512: [16, 64, 192], 4096: [8, 32, 64], 8192: [4, 16, 32, 64],
        32768: [1, 4, 16], 65536: [1, 4, 8],
    })
    results, selected = [], {}
    for length, candidates in sorted((int(length), values) for length, values in scenarios.items()):
        if length + output_tokens >= backend.max_model_len:
            continue
        measured = []
        kv = capacity.get("kv_cache_size_tokens")
        slots = min(sequence_limit, max(1, kv // (length + output_tokens))) if kv else sequence_limit
        counts = sorted({min(candidate, slots) for candidate in candidates})
        if not capacity["supports_concurrent_batch"]:
            counts = [1]
        for count in counts:
            trials = []
            for repeat in range(repeats):
                requests = [
                    smoke_request(backend, ordinary, length, f"{length}/{count}/{repeat}/{index}")
                    for index in range(count)
                ]
                prefix_cache_reset = backend.backend.clear_prefix_cache()
                started = perf_counter()
                replies = backend.generate(requests, batch_size=count, use_cache=False)
                elapsed = perf_counter() - started
                good = [reply for reply in replies if reply.output_tokens and reply.finish_reason in ("stop", "length")]
                outputs = sum(reply.output_tokens for reply in good)
                trials.append({
                    "passed": len(good) == count, "elapsed_seconds": elapsed,
                    "input_tokens": sum(reply.input_tokens for reply in replies), "output_tokens": outputs,
                    "prefix_cached_tokens": sum(reply.extra.get("cached_input_tokens", 0) for reply in replies),
                    "prefix_cache_reset": prefix_cache_reset,
                    "preemptions": sum(reply.extra.get("preemptions") or 0 for reply in replies),
                    "output_tokens_per_second": outputs / elapsed, "requests_per_second": len(good) / elapsed,
                    "finish_reasons": sorted({reply.finish_reason or "" for reply in replies}),
                })
            passed = all(trial["passed"] for trial in trials)
            rate = median(trial["output_tokens_per_second"] for trial in trials)
            results.append({"target_tokens": length, "batch": count, "passed": passed, "output_tokens_per_second": rate, "trials": trials})
            if progress:
                progress(results)
            if passed:
                measured.append((count, rate))
        if measured:
            fastest = max(rate for _, rate in measured)
            selected[length] = min(count for count, rate in measured if rate >= fastest * 0.90)
    return results, {phase: selected[length] for phase, length in PHASE_BANDS.items() if length in selected}


def run_smoke(path, backend, job, runtime, model):
    from .store import environment

    checks = smoke_check(backend, job, runtime)
    report_path = path / "smoke.json"
    report = {
        "model": job["model"], "model_config": model, "runtime": runtime,
        "environment": environment(), "max_model_len": backend.max_model_len,
        "capacity": backend.backend.capacity(),
        "checks": checks, "passed": all(check["passed"] for check in checks),
    }
    write_json(report_path, report)
    if not report["passed"]:
        raise RuntimeError("Smoke generation or JSON parsing failed. See smoke.json.")
    results, recommended = benchmark_batches(
        backend, job, runtime, progress=lambda trials: write_json(report_path, {**report, "trials": trials}),
    )
    report.update(
        trials=results, recommended_phase_batches=recommended, model_session=backend.backend.stats(),
        batch_sweep_complete=True,
    )
    write_json(report_path, report)
    return True


def export_profile(run):
    import json

    from .queue import json_file

    reports = [json_file(path) for path in sorted(run.glob("jobs/*/smoke.json"))]
    reports = [result for result in reports if result.get("passed") and result.get("recommended_phase_batches")]
    if not reports:
        raise SystemExit(f"No successful batch measurements under {run}.")
    backends = {result["runtime"]["backend"] for result in reports}
    if len(backends) != 1 or backends == {"mock"}:
        raise SystemExit("Export one real inference backend per batch profile.")
    models = {result["model"]: result for result in reports}

    def devices(result):
        return [device["gpu_name"] for device in result["model_session"].get("gpu_memory", []) if device.get("gpu_name")]

    profile = {
        "format": "filibuster-batch-profile-v1",
        "backend": next(iter(backends)),
        "gpu": sorted({gpu for result in reports for gpu in result["environment"]["gpu"]}),
        "devices": {model: devices(result) for model, result in models.items()},
        "model_revisions": {model: result["model_config"]["revision"] for model, result in models.items()},
        "resources": {"model_overrides": {
            model: {"phase_batches": result["recommended_phase_batches"]} for model, result in models.items()
        }},
    }
    path = run / "batch_profile.json"
    write_json(path, profile)
    print(json.dumps({"path": str(path), "models": sorted(models)}, ensure_ascii=False))
