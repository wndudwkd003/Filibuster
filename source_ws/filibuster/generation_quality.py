"""Select a generation budget from completed matched-cap quality checks."""

from collections import Counter, defaultdict
from pathlib import Path
import csv
import json

from .config import PROJECT, planned_jobs
from .queue import json_file, model_runtime
from .store import write_json


def generation_profile(run: Path) -> Path:
    analysis = run / "analysis"
    manifest = json_file(analysis / "manifest.json")
    if manifest["coverage"]["scope"] != "complete":
        raise SystemExit("Generation-budget selection requires the completed calibration panel.")
    jobs = {}
    models = json_file(run / "models.json")
    datasets = json_file(run / "manifest.json")
    provenance = {}
    totals = defaultdict(Counter)
    observed = defaultdict(dict)
    fields = ("parsed_answers", "valid_answers", "truncated_calls", "structured_evidence_answers", "n_agents", "output_tokens")
    with (analysis / "rounds.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["round"] != "0":
                continue
            job_id = row["job_id"]
            if job_id not in jobs:
                jobs[job_id] = json_file(run / "jobs" / job_id / "config.json")
            job = jobs[job_id]
            trials = int(float(row["n_agents"]))
            if row["item_id"] in observed[job_id] or trials != job["debate"]["num_agents"]:
                raise SystemExit(f"Calibration responses are incomplete or duplicated for {job_id}/{row['item_id']}.")
            observed[job_id][row["item_id"]] = trials
            generation = job["generation"]
            runtime = job.get("runtime") or model_runtime(job)
            key = (row["model"], row["dataset"], job["split"], runtime["backend"],
                   runtime.get("quantization"), json.dumps(generation, sort_keys=True))
            provenance[key] = {
                "revision": models[row["model"]]["revision"], "backend": runtime["backend"],
                "quantization": runtime.get("quantization"), "split": job["split"],
                "data_sha256": datasets[row["dataset"]]["splits"][job["split"]]["sha256"],
            }
            for field in fields:
                totals[key][field] += int(float(row.get(field) or 0))
            if row.get("text_evidence_answers") not in ("", None):
                totals[key]["text_evidence_answers"] += int(float(row["text_evidence_answers"]))
                totals[key]["text_evidence_trials"] += trials
    if len(observed) != manifest["coverage"]["jobs"]["complete"] or any(
        set(items) != set(json_file(run / "jobs" / job_id / "manifest.json")["item_ids"])
        for job_id, items in observed.items()
    ):
        raise SystemExit("Calibration rows do not match the completed runs and frozen item lists.")
    comparisons = []
    for key, count in totals.items():
        model, dataset, _, _, _, settings = key
        generation = json.loads(settings)
        trials = count["n_agents"]
        if not trials:
            continue
        comparisons.append({
            "model": model, "dataset": dataset, "generation": generation, "responses": trials,
            "json_rate": count["parsed_answers"] / trials, "valid_answer_rate": count["valid_answers"] / trials,
            "cap_rate": count["truncated_calls"] / trials,
            "structured_evidence_rate": count["structured_evidence_answers"] / trials,
            "text_evidence_rate": (count["text_evidence_answers"] / count["text_evidence_trials"]
                                   if count["text_evidence_trials"] else None),
            "mean_output_tokens": count["output_tokens"] / trials,
            "provenance": provenance[key],
        })
    selection = defaultdict(dict)
    comparisons.sort(key=lambda row: (row["model"], row["dataset"], row["generation"]["max_new_tokens"]))
    for row in comparisons:
        if row["json_rate"] >= 0.95 and row["valid_answer_rate"] >= 0.95 and row["cap_rate"] <= 0.05:
            selection[row["model"]].setdefault(row["dataset"], row["generation"])
    path = run / "generation_profile.json"
    write_json(path, {
        "experiment": run.name,
        "selection_rule": {"min_json_rate": .95, "min_valid_answer_rate": .95, "max_cap_rate": .05},
        "profiles": dict(selection), "checks": comparisons,
    })
    return path


def calibrated_settings(plan, paths, data):
    models = json_file(PROJECT / "configs/models.json")
    profiles = [json_file(path) for path in paths]
    candidates = defaultdict(list)
    for profile in profiles:
        for case in profile["checks"]:
            model, dataset = case["model"], case["dataset"]
            if (case["json_rate"] >= .95 and case["valid_answer_rate"] >= .95 and case["cap_rate"] <= .05
                    and case.get("provenance")):
                candidates[model, dataset].append(case)

    manifests = {}
    settings = defaultdict(dict)
    missing = set()
    for job in planned_jobs(plan):
        if job["mode"] == "smoke":
            continue
        model, dataset, split = (job[key] for key in ("model", "dataset", "split"))
        if dataset not in manifests:
            manifests[dataset] = json_file(data / dataset / "manifest.json")
        runtime = model_runtime(job)
        source = {
            "revision": models[model]["revision"], "backend": runtime["backend"], "quantization": runtime.get("quantization"),
            "split": split, "data_sha256": manifests[dataset]["splits"][split]["sha256"],
        }
        generation = {key: value for key, value in job["generation"].items() if key != "max_new_tokens"}
        compatible = [case["generation"]["max_new_tokens"] for case in candidates[model, dataset]
                      if case["provenance"] == source and
                      {key: value for key, value in case["generation"].items() if key != "max_new_tokens"} == generation]
        if not compatible:
            missing.add((model, dataset, split))
            continue
        cap = min(compatible)
        previous = settings[model].setdefault(dataset, {"max_new_tokens": cap})
        if previous["max_new_tokens"] != cap:
            missing.add((model, dataset, split))
    if missing:
        labels = ", ".join("/".join(keys) for keys in sorted(missing))
        raise SystemExit(f"No passing calibration for matching generation settings, model runtime, and data split: {labels}")
    return dict(settings)
