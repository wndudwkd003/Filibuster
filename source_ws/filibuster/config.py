from copy import deepcopy
from itertools import product
import json
from pathlib import Path

from .schema import stable_id

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
ALL_MODELS = ["qwen35_9b", "gemma4_12b", "ministral3_8b", "phi4_mini"]
ALL_DATASETS = ["simpleqa", "math500", "proofwriter", "musique", "hiddenbench"]
CORE_CONTEXTS = ["full_history", "sliding_window", "recursive_summary"]
NO_HISTORY_CONTEXTS = ("adapter_only", "no_history")
PARAMETRIC_METHODS = {"lora_ttt", "generative_adapter", "state_aligned"}
EXPERIMENT_GPUS = (2, 3)
SUPPORTED_EXPERIMENT_GPUS = (0, 1, 2, 3)
DEFAULT_ACTIONS = ["continue", "practical_replay", "independent", "explore", "placebo_replay", "oracle_replay"]
CHECKPOINTS = [0, 1, 2, 4, 8, 16, 32, 64, 128]

DEFAULTS = {
    "split": "pilot",
    "models": ALL_MODELS,
    "datasets": ALL_DATASETS,
    "contexts": CORE_CONTEXTS,
    "seeds": DEFAULT_SEEDS,
    "debate": {"num_agents": 3, "max_rounds": 32, "checkpoints": CHECKPOINTS},
    "generation": {"max_new_tokens": 512, "temperature": 0.7, "top_p": 0.95, "thinking": False},
    "context_settings": {
        "budget": 8192, "full_budget": 130560, "summary_max_tokens": 768,
        "summary_update_interval": 2, "retrieval_top_k": 8,
    },
    "information": {"datasets": ["proofwriter", "hiddenbench", "musique"], "probe_rounds": [4, 8, 16, 32, 64]},
    "interventions": {"rounds": [4, 8, 16, 32, 64], "actions": DEFAULT_ACTIONS, "evidence_tokens": 256},
    "resources": {
        "available_gpus": list(EXPERIMENT_GPUS), "execution_mode": "independent", "backend": "vllm", "request_batch": 512,
        "gpu_memory_utilization": 0.90, "max_model_len": 131072, "max_num_seqs": 512,
        "max_num_batched_tokens": 32768, "enable_prefix_caching": True,
    },
    "sampling": {"seed": 42},
}


def merge(base: dict, overrides: dict) -> dict:
    combined = deepcopy(base)
    for key, value in overrides.items():
        combined[key] = merge(combined[key], value) if isinstance(value, dict) and isinstance(combined.get(key), dict) else deepcopy(value)
    return combined


def read_plan(path: Path) -> dict:
    import yaml

    b200 = json.loads((PROJECT / "configs/b200_runtime.json").read_text())
    defaults = merge(DEFAULTS, {"resources": b200})
    plan = merge(defaults, yaml.safe_load(path.read_text()))
    for key in ("models", "datasets", "contexts", "seeds"):
        plan[key] = list(plan[key])
    return plan


def planned_jobs(plan: dict) -> list[dict]:
    plan = json.loads(json.dumps(plan))
    stages = plan.get("stages", [{"name": "debate", "priority": 0}])
    defaults = {key: val for key, val in plan.items() if key not in ("stages", "analysis")}
    jobs = []
    for stage in stages:
        config = merge(defaults, stage)
        mode = config.get("mode", "debate")
        datasets = ["synthetic_smoke"] if mode == "smoke" else config["datasets"]
        for model, dataset, context, seed in product(config["models"], datasets, config["contexts"], config["seeds"]):
            job = {
                key: value for key, value in config.items()
                if key not in ("models", "datasets", "contexts", "seeds", "dataset_sources", "name")
            }
            job.update(
                model=model, dataset=dataset, context=context, seed=seed, mode=mode,
                variant=config.get("variant", "default"), stage=stage["name"],
                priority=stage.get("priority", 0), experiment=plan["experiment"],
                resource_overrides=stage.get("resources", {}),
            )
            profile = config.get("generation_profiles", {}).get(model, {}).get(dataset)
            if profile is not None:
                job["generation"] = merge(job["generation"], profile)
            adaptation = job.get("adaptation", {})
            if adaptation.get("method") in PARAMETRIC_METHODS and (
                mode not in ("debate", "offline") or context not in (*NO_HISTORY_CONTEXTS, "sliding_window")
                or job["interventions"].get("actions")
            ):
                raise SystemExit("Parametric memory requires windowed or history-free debate or fixed-transcript replay without forks.")
            job["job_id"] = stable_id(job)[:24]
            jobs.append(job)

    seen = set()
    for job in jobs:
        fields = ("mode", "model", "dataset", "context", "split", "variant", "seed")
        coordinates = tuple(job[field] for field in fields)
        if coordinates in seen:
            raise SystemExit(f"Duplicate experiment condition in {job['stage']}: {coordinates}. Set a distinct variant.")
        seen.add(coordinates)
        if job["mode"] not in ("offline", "baselines", "interventions"):
            continue
        candidates = [
            source for source in jobs
            if source["mode"] == "debate"
            and not source.get("disclosure")
            and source.get("adaptation", {}).get("method") not in PARAMETRIC_METHODS
            and all(source[key] == job[key] for key in ("model", "dataset", "seed", "split"))
            and source["variant"] == job.get("source_variant", job["variant"])
            and source["context"] == (
                job["context"] if job.get("source_context") == "same" else job.get("source_context", "full_history")
            )
            and source["debate"]["max_rounds"] >= job["debate"]["max_rounds"]
            and source.get("sample_limit") == job.get("sample_limit")
            and source["generation"] == job["generation"]
            and source["debate"]["num_agents"] == job["debate"]["num_agents"]
            and source["priority"] <= job["priority"]
            and (
                job["mode"] != "interventions" or (
                    source["context_settings"] == job["context_settings"]
                    and source.get("protocol") == job.get("protocol")
                    and source.get("personas") == job.get("personas")
                )
            )
        ]
        if not candidates and not job.get("source_job"):
            raise SystemExit(f"Stage {job['stage']} needs a matching source debate for {job['model']}/{job['dataset']}/{job['seed']}")
        job["source_job"] = job.get("source_job") or min(candidates, key=lambda source: source["priority"])["job_id"]
    return sorted(jobs, key=lambda job: job["priority"])


def requested_datasets(plan: dict) -> list[str]:
    return sorted({job["dataset"] for job in planned_jobs(plan) if job["mode"] != "smoke"})
