from collections import defaultdict
from dataclasses import asdict

from .engine import job_labels, turns_in
from .metrics import call_metrics, round_metrics
from .prompts import INDEPENDENT, make_request, with_history
from .schema import Turn, parse_job_turn
from .store import write_jsonl


def refine(samples, pending, latest, backend, job, step, count, offset):
    histories = defaultdict(list)
    for microstep in range(count):
        requests = [
            with_history(make_request(
                samples[item], 0, step + 1, job,
                instruction="Re-evaluate your previous reasoning, correct mistakes, and solve the question independently.",
                seed_namespace="refinement", seed_index=microstep,
            ), latest[item].public_text())
            for item in pending
        ]
        for item, generation in zip(pending, backend.generate(requests, reuse=False, phase="baselines")):
            latest[item] = parse_job_turn(job, 0, offset + microstep + 1, generation)
            histories[item].append(latest[item])
    return histories


def refinement_metrics(sample, turns, earlier=None):
    result = round_metrics(sample, turns[-1:])
    costs = call_metrics(turns)
    result.update(costs)
    for key in ("input_tokens", "output_tokens", "model_calls", "cached_calls", "submitted_model_calls"):
        result[f"cumulative_{key}"] = costs[key] + (earlier.get(f"cumulative_{key}", 0) if earlier else 0)
    return result


def run_baselines(experiment, source):
    store, job, samples, backend = experiment.store, experiment.job, experiment.samples, experiment.backend
    agents = job["debate"]["num_agents"]
    initial = source.steps("debate", 0)
    independent = {item: turns_in(initial[item]) for item in samples}
    reference = job["dataset"] == "hiddenbench"
    first = store.steps("baseline", 0)
    pending = [item for item in samples if item not in first]
    if pending:
        if experiment.stopping():
            return False
        full = {
            item: parse_job_turn(job, 0, 0, gen)
            for item, gen in zip(pending, backend.generate([
                make_request(samples[item], None, 0, job, seed_namespace="full_information")
                for item in pending
            ], phase="baselines"))
        } if reference else {}
        latest = {item: independent[item][0] for item in pending}
        initial_refinements = refine(samples, pending, latest, backend, job, 0, agents - 1, 0)
        rows = {}
        for item in pending:
            turns = independent[item]
            sample = samples[item]
            sequence = [turns[0], *initial_refinements[item]]
            scores = {
                "single_agent": round_metrics(sample, turns[:1]),
                "majority_voting": round_metrics(sample, turns),
                "self_consistency": round_metrics(sample, turns),
                "iterative_self_refinement": refinement_metrics(sample, sequence),
            }
            if reference:
                scores["single_agent_full_information"] = round_metrics(sample, [full[item]])
            rows[item] = {
                "scores": scores, "independent": [], "refinements": [asdict(turn) for turn in sequence],
                "full_information": asdict(full[item]) if reference else None,
            }
        store.write("baseline", 0, rows)
        first.update(rows)

    later = [step for step in job["debate"]["checkpoints"] if 0 < step <= experiment.rounds]
    summaries = {item: first[item]["scores"] for item in samples}
    refinements = {item: Turn(**first[item]["refinements"][-1]) for item in samples}
    for step in range(1, max(later, default=0) + 1):
        if experiment.stopping():
            return False
        saved = store.steps("baseline", step)
        pending = [item for item in samples if item not in saved]
        independent_requests = []
        for item in pending:
            for agent in range(agents):
                independent_requests.append(make_request(
                    samples[item], agent, step, job,
                    instruction=INDEPENDENT, history=False, seed_namespace="self_consistency",
                ))
        new_samples = defaultdict(list)
        keys = [(item, agent) for item in pending for agent in range(agents)]
        for (item, agent), gen in zip(keys, backend.generate(independent_requests, reuse=False, phase="baselines")):
            new_samples[item].append(parse_job_turn(job, agent, step, gen))
        new_refinements = refine(samples, pending, refinements, backend, job, step, agents, step * agents - 1)
        rows = {}
        for item in pending:
            all_independent = independent[item] + new_samples[item]
            trial = round_metrics(samples[item], all_independent)
            refinement = refinement_metrics(
                samples[item], new_refinements[item], summaries[item]["iterative_self_refinement"],
            )
            rows[item] = {
                "scores": {"self_consistency": trial, "iterative_self_refinement": refinement},
                "independent": [asdict(turn) for turn in new_samples[item]],
                "refinements": [asdict(turn) for turn in new_refinements[item]],
            }
        store.write("baseline", step, rows)
        saved.update(rows)
        for item, row in saved.items():
            independent[item].extend(Turn(**turn) for turn in row["independent"])
            refinements[item] = Turn(**row["refinements"][-1])
            summaries[item] = row["scores"]

    labels = job_labels(job)
    write_jsonl(store.path / "metrics/baselines.jsonl", (
        {**labels, "item_id": item, "round": step, "baseline": label, **metric}
        for item, step, row in store.records("baseline") if step in {0, *later}
        for label, metric in row["scores"].items()
    ))
    write_jsonl(store.path / "raw/baseline_responses.jsonl", (
        {**labels, "item_id": item, "round": step, **row}
        for item, step, row in store.records("baseline")
    ))
    return True
