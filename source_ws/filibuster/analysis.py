"""Export long-format results, statistical comparisons, and figures from the RunStore."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from sys import intern

import numpy as np
import pandas as pd

from .figures import generate_figures
from .information import PROBE_SCORE_FIELDS, parse_probe
from .statistics import (
    BASE_KEYS,
    DESIGN_KEYS,
    PAIR_KEYS,
    correct_families,
    failed_execution,
    intervention_comparisons,
    mixed_effects,
    offline_retention_comparisons,
    paired_effect,
    parametric_recall_comparisons,
    round_comparisons,
)


DOMAINS = {
    "simpleqa": "Factual knowledge",
    "math500": "Mathematical reasoning",
    "proofwriter": "Logical reasoning",
    "musique": "Multi-hop QA",
    "hiddenbench": "Distributed information",
}

TRAJECTORY_KEYS = [*DESIGN_KEYS, "seed", "item_id"]
OUTCOME_COLUMNS = [
    "correct", "em", "f1", "support_em", "support_f1", "agreement", "entropy", "confidence", "rationale_diversity",
    "evidence_overlap", "correct_minority_survives", "correct_to_wrong_rate",
    "wrong_to_correct_rate", "correct_to_wrong_frequency", "wrong_to_correct_frequency",
    "wrong_consensus_rate", "error_persistence_rate", "input_tokens", "output_tokens",
    "model_calls", "cumulative_input_tokens", "cumulative_output_tokens", "cumulative_model_calls",
    "wall_seconds", "peak_vram_bytes", "prefill_tokens_per_second", "decode_tokens_per_second",
    "compression_ratio", "retrieval_seconds", "memory_update_seconds", "adapter_update_seconds",
    "parse_failures", "overflow_calls", "truncated_calls", "cached_calls", "time_to_recovery",
    "generation_error_calls", "execution_failed", "executed_correct", "submitted_model_calls",
    "restored_claims", "selection_seconds", "recovered_answers", "structured_evidence_answers", "text_evidence_answers",
    "initial_correct_retention", "initial_wrong_recovery",
]
INFORMATION_COLUMNS = [
    "known_valid", "archived_valid", "stored_valid", "present_valid", "retention",
    "relevant_known", "relevant_present", "relevant_retention", "relevance_label_coverage",
    "agent_mean_retention", "gain", "source_gain", "derived_gain", "loss", "loss_rate",
    "newly_accessible", "recovered", "recovery_rate", "private_shared", "private_total", "private_sharing_rate",
    "lexical_redundancy_rate", "semantic_redundancy_rate", "unsupported_claim_rate", "invalid_claim_rate",
    "same_round_duplicate_rate", "verified_relevant_gain",
]
MEMORY_COST_COLUMNS = [
    "source_history_tokens", "active_prompt_tokens", "history_input_bytes", "input_tokens", "output_tokens", "cached_calls",
    "adaptation_target_tokens", "adaptation_gradient_tokens", "state_bytes_written", "adapter_update_seconds",
    "memory_update_seconds", "compression_seconds", "retrieval_seconds", "cumulative_online_call_seconds",
]


def load_table(run_dir: Path, pattern: str, columns: set[str] | None = None) -> pd.DataFrame:
    frames = []
    rows = []
    identifiers = {*TRAJECTORY_KEYS, "mode", "scope", "stage", "experiment", "job_id", "action", "baseline",
                   "domain", "information_method"}
    for path in sorted(run_dir.glob(f"jobs/*/{pattern}")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    rows.append({
                        name: intern(value) if name in identifiers and isinstance(value, str) else value
                        for name, value in row.items() if columns is None or name in columns
                    })
                    if len(rows) == 16384:
                        frames.append(pd.DataFrame.from_records(rows))
                        rows.clear()
    if rows:
        frames.append(pd.DataFrame.from_records(rows))
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if "dataset" in table and "domain" not in table:
        table["domain"] = table["dataset"].map(DOMAINS).fillna(table["dataset"])
    return table


def table_write(table: pd.DataFrame, directory: Path, name: str) -> None:
    csv = directory / f"{name}.csv"
    parquet = directory / f"{name}.parquet"
    if table.empty:
        csv.unlink(missing_ok=True)
        parquet.unlink(missing_ok=True)
        return
    table.to_csv(csv, index=False)
    table.to_parquet(parquet, index=False)


def mark_outcomes(rounds: pd.DataFrame) -> pd.DataFrame:
    if rounds.empty:
        return rounds
    rounds = rounds.sort_values([*TRAJECTORY_KEYS, "round"], kind="stable").copy()
    rounds["correct"] = rounds["correct"].astype(float)
    rounds["execution_failed"] = failed_execution(rounds)
    rounds["executed_correct"] = rounds["correct"].where(~rounds["execution_failed"])
    initial = rounds.loc[rounds["round"].eq(0), [*TRAJECTORY_KEYS, "executed_correct"]].rename(
        columns={"executed_correct": "initial_correct"},
    )
    rounds = rounds.merge(initial, on=TRAJECTORY_KEYS, how="left", validate="many_to_one")
    rounds["initial_correct_retention"] = rounds["executed_correct"].where(rounds["initial_correct"].eq(1))
    rounds["initial_wrong_recovery"] = rounds["executed_correct"].where(rounds["initial_correct"].eq(0))
    groups = rounds.groupby(TRAJECTORY_KEYS, sort=False)
    previous = groups["executed_correct"].shift()
    executed = rounds["executed_correct"]
    adjacent = rounds["round"].sub(groups["round"].shift()).eq(1)
    comparable = adjacent & previous.notna() & executed.notna()
    lost = previous.eq(1) & executed.eq(0)
    recovered = previous.eq(0) & executed.eq(1)
    persistent = previous.eq(0) & executed.eq(0)
    rounds["correct_to_wrong_rate"] = lost.astype(float).where(comparable & previous.eq(1))
    rounds["wrong_to_correct_rate"] = recovered.astype(float).where(comparable & previous.eq(0))
    rounds["correct_to_wrong_frequency"] = lost.astype(float).where(comparable)
    rounds["wrong_to_correct_frequency"] = recovered.astype(float).where(comparable)
    rounds["error_persistence_rate"] = persistent.astype(float).where(comparable & previous.eq(0))
    if "agreement" in rounds:
        wrong_consensus = rounds["agreement"].eq(1) & executed.eq(0)
        rounds["wrong_consensus_rate"] = wrong_consensus.astype(float).where(
            rounds["agreement"].notna() & executed.notna(),
        )
    return rounds


def aggregate(table: pd.DataFrame, keys: list[str], wanted: list[str]) -> pd.DataFrame:
    if table.empty:
        return pd.DataFrame()
    metrics = [column for column in wanted if column in table]
    grouped = table.groupby(keys, as_index=False, sort=True, dropna=False)
    statistics = grouped[metrics].mean()
    counts = grouped.agg(observations=("item_id", "count"), distinct_items=("item_id", "nunique"))
    return statistics.merge(counts, on=keys, validate="one_to_one")


def memory_budget_comparisons(rounds, config):
    cost = "cumulative_online_call_seconds"
    policies = set(config.get("memory_cost_reference_contexts", ()))
    if rounds.empty or not policies or cost not in rounds:
        return []
    comparison = []
    checkpoints = config.get("primary_rounds", ())
    for (model, dataset, split), panel in rounds.groupby(["model", "dataset", "split"]):
        controls = panel[panel["variant"].eq("default") & panel["context"].isin(policies)]
        for (variant, context), candidate in panel[panel["variant"].ne("default")].groupby(["variant", "context"]):
            costs = candidate[[*PAIR_KEYS, "round", cost, "executed_correct"]].dropna().sort_values([cost, "round"])
            for (reference, step), targets in controls[controls["round"].isin(checkpoints)].groupby(["context", "round"]):
                budget = targets[[*PAIR_KEYS, cost, "executed_correct"]].dropna().rename(columns={cost: "budget"})
                if costs.empty or budget.empty:
                    continue
                matched = pd.merge_asof(budget.sort_values("budget"), costs, by=PAIR_KEYS, left_on="budget",
                                        right_on=cost, direction="backward", suffixes=("_ref", "")).dropna(subset=[cost])
                if matched.empty:
                    continue
                result = paired_effect(matched, matched[[*PAIR_KEYS, "executed_correct_ref"]].rename(
                    columns={"executed_correct_ref": "executed_correct"}), config, outcome="executed_correct")
                comparison.append({
                    "family": "memory_budget", "model": model, "dataset": dataset, "split": split, "variant": variant,
                    "context": context, "candidate": variant, "reference": reference, "round": step,
                    "mean_budget_seconds": matched["budget"].mean(), "mean_candidate_seconds": matched[cost].mean(),
                    "mean_candidate_round": matched["round"].mean(), **result,
                })
    return comparison


def mark_probe_outcomes(probes: pd.DataFrame) -> pd.DataFrame:
    if probes.empty:
        return probes
    blank = pd.Series(None, index=probes.index, dtype=object)
    status = probes.get("probe_status", blank).copy()
    legacy = status.isna()
    generations = probes.get("generation", blank)
    status.loc[legacy] = [
        parse_probe(gen.get("text") or "", gen.get("finish_reason", ""))[0] if isinstance(gen, dict) else "unknown"
        for gen in generations.loc[legacy]
    ]
    scored = status.eq("valid")
    marked = probes.assign(
        probe_status=status, probe_scored=scored, probe_length_hit=status.eq("length"),
        probe_malformed=status.eq("malformed"), probe_execution_failed=status.eq("execution_failed"),
    )
    if "generation" in marked:
        # Parquet cannot store an empty generation metadata struct.
        marked["generation"] = [
            {**generation, "extra": None} if isinstance(generation, dict) and generation.get("extra") == {} else generation
            for generation in generations
        ]
    for field in PROBE_SCORE_FIELDS:
        if field in marked:
            marked[field] = marked[field].where(scored)
    return marked


def collect_trajectories(rounds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if rounds.empty:
        return pd.DataFrame(), pd.DataFrame()
    summaries, episodes = [], []
    for values, trace in rounds.groupby(TRAJECTORY_KEYS, sort=False):
        design = dict(zip(TRAJECTORY_KEYS, values))
        outcome = "executed_correct" if "executed_correct" in trace else "correct"
        results = trace.dropna(subset=[outcome])
        if results.empty:
            continue
        r = results["round"].to_numpy()
        score = results[outcome].to_numpy()
        contiguous = r[0] == 0 and np.all(np.diff(r) == 1)
        auc = np.trapezoid(score, r) / r[-1] if contiguous and r[-1] else np.nan
        summaries.append({
            **design, "first_round": int(r[0]), "last_round": int(r[-1]), "rounds_observed": len(r),
            "initial_correct": score[0] if r[0] == 0 else np.nan, "final_correct": score[-1],
            "area_under_curve": auc,
        })
        start = None
        for index, (round_index, correct) in enumerate(zip(r, score)):
            if start is not None and round_index - r[index - 1] > 1:
                episodes.append(episode(design, start, int(r[index - 1]), censored=True))
                start = None
            if start is not None and correct:
                episodes.append(episode(design, start, int(round_index), censored=False))
                start = None
            elif start is None and not correct:
                start = int(round_index)
        if start is not None:
            episodes.append(episode(design, start, int(r[-1]), censored=True))
    return pd.DataFrame(summaries), pd.DataFrame(episodes)


def episode(design: dict, start: int, end: int, censored: bool) -> dict:
    return {
        **design, "first_wrong_round": start, "last_observed_round": end,
        "right_censored": censored, "duration_rounds": end - start,
    }


def summarize_trajectories(table: pd.DataFrame, rounds: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return pd.DataFrame()
    keys = [*DESIGN_KEYS, "seed", "last_round"]
    metrics = ["initial_correct", "final_correct", "area_under_curve"]
    totals = aggregate(table, keys, metrics)
    allowed_rounds = table[TRAJECTORY_KEYS + ["last_round"]]
    by_round = rounds.merge(allowed_rounds, on=TRAJECTORY_KEYS, validate="many_to_one")
    outcome = "executed_correct" if "executed_correct" in by_round else "correct"
    peaks = by_round.groupby(keys + ["round"], as_index=False)[outcome].mean().dropna(subset=[outcome])
    peaks = peaks.loc[peaks.groupby(keys)[outcome].idxmax()].rename(
        columns={outcome: "peak_accuracy", "round": "peak_accuracy_round"},
    )
    return totals.merge(peaks, on=keys, validate="one_to_one")


def utility_advantages(contrasts: pd.DataFrame) -> pd.DataFrame:
    if contrasts.empty:
        return pd.DataFrame()
    utilities = contrasts[contrasts["family"].eq("utility") & contrasts["p_holm"].lt(0.05)]
    keys = [*DESIGN_KEYS, "candidate"]
    rows = []
    for _, group in utilities.groupby(keys, sort=True):
        positive = group[group["ci_low"].gt(0)].sort_values("round")
        negative = group[group["ci_high"].lt(0)].sort_values("round")
        if positive.empty:
            continue
        confirmed = positive[positive["round"].gt(negative["round"].min())]
        first = (positive if confirmed.empty else confirmed).iloc[0].to_dict()
        first["first_action_advantage_round"] = int(positive.iloc[0]["round"])
        first["crossover_confirmed"] = not confirmed.empty
        if not confirmed.empty:
            later = int(confirmed.iloc[0]["round"])
            first.update(
                crossover_round=later,
                prior_continuation_advantage_round=int(negative[negative["round"].lt(later)]["round"].max()),
            )
        rows.append(first)
    return pd.DataFrame(rows)


def compare_replay_modes(information: pd.DataFrame) -> pd.DataFrame:
    if information.empty or "mode" not in information:
        return pd.DataFrame()
    keys = [*TRAJECTORY_KEYS, "round"]
    value_cols = ["retention", "relevant_retention", "known_valid", "present_valid"]
    offline = information[information["mode"].eq("offline")][keys + value_cols].drop_duplicates(keys)
    online = information[information["mode"].eq("debate")][keys + value_cols].drop_duplicates(keys)
    paired = offline.merge(online, on=keys, suffixes=("_offline", "_online"), validate="one_to_one")
    for column in value_cols:
        paired[f"{column}_delta"] = paired[f"{column}_offline"] - paired[f"{column}_online"]
    return paired


def unique_design_rows(table: pd.DataFrame, keys: list[str]) -> tuple[pd.DataFrame, int]:
    if table.empty:
        return table, 0
    conflicts = table.duplicated(keys, keep=False)
    return table.loc[~conflicts], int(conflicts.sum())


def queue_coverage(run_dir: Path) -> dict:
    queue = run_dir.parent / "queue.sqlite"
    if not queue.is_file():
        return {"scope": "unregistered"}
    with closing(sqlite3.connect(f"{queue.resolve().as_uri()}?mode=ro", uri=True, timeout=5)) as conn:
        jobs = dict(conn.execute(
            "SELECT status,count(*) FROM jobs WHERE experiment=? GROUP BY status", (run_dir.name,),
        ))
    if not jobs:
        return {"scope": "unregistered"}
    complete = jobs.get("complete", 0) == sum(jobs.values())
    return {"scope": "complete" if complete else "interim", "jobs": jobs}


def analyze(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    coverage = queue_coverage(run_dir)
    config_path = run_dir / "config.json"
    plan = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    config = dict(plan.get("analysis", {}))
    configured_seeds = plan.get("seeds") or plan.get("sampling", {}).get("seeds")
    if "seeds" not in config and configured_seeds:
        config["seeds"] = configured_seeds
    directory = run_dir / "analysis"
    directory.mkdir(parents=True, exist_ok=True)

    fields = {
        "rounds": "metrics/rounds.jsonl",
        "baselines": "metrics/baselines.jsonl",
        "interventions": "metrics/interventions.jsonl",
        "information_transitions": "information/transitions.jsonl",
        "probes": "information/probes.jsonl",
        "offline_replay": "information/offline_replay.jsonl",
        "context_activations": "contexts/first_activation.jsonl",
        "adapter_updates": "metrics/adapter_updates.jsonl",
    }
    info_labels = {*TRAJECTORY_KEYS, "round", "experiment", "job_id", "stage", "mode",
                   "scope", "agent", "information_method"}
    scalar_columns = {"information_transitions": info_labels | set(INFORMATION_COLUMNS)}
    tables = {
        name: load_table(run_dir, pattern, scalar_columns.get(name))
        for name, pattern in fields.items()
    }
    rounds, duplicate_rounds = unique_design_rows(tables["rounds"], [*TRAJECTORY_KEYS, "round"])
    rounds = mark_outcomes(rounds)
    tables["rounds"] = rounds
    transitions = tables["information_transitions"]
    if not transitions.empty and "mode" not in transitions:
        transitions = transitions.assign(mode="debate")
    group_information = transitions[transitions["scope"].eq("group")] if not transitions.empty else transitions
    group_information, duplicate_group_information = unique_design_rows(
        group_information, [*TRAJECTORY_KEYS, "round", "mode"],
    )
    probes = tables["probes"] = mark_probe_outcomes(tables["probes"])
    interventions, duplicate_interventions = unique_design_rows(
        tables["interventions"], [*TRAJECTORY_KEYS, "round", "action"],
    )
    baselines = tables["baselines"]
    statistics_baselines, duplicate_baselines = unique_design_rows(
        baselines, [*BASE_KEYS, "baseline", "round", *PAIR_KEYS],
    )
    contrast_rows = [
        *round_comparisons(rounds, statistics_baselines, config),
        *intervention_comparisons(interventions, config),
        *offline_retention_comparisons(group_information, config),
        *parametric_recall_comparisons(probes, config),
        *memory_budget_comparisons(rounds, config),
    ]
    tests = correct_families(pd.DataFrame(contrast_rows))
    advantages = utility_advantages(tests)
    trajectory, errors = collect_trajectories(rounds)

    grouped = {
        "accuracy_by_seed": aggregate(rounds, [*DESIGN_KEYS, "round", "seed"], OUTCOME_COLUMNS),
        "accuracy_round_summary": aggregate(rounds, [*DESIGN_KEYS, "round"], OUTCOME_COLUMNS),
        "baseline_by_seed": aggregate(baselines, [*DESIGN_KEYS, "baseline", "round", "seed"], OUTCOME_COLUMNS),
        "intervention_by_seed": aggregate(
            interventions, [*DESIGN_KEYS, "round", "action", "seed"],
            ["before_correct", "utility", *OUTCOME_COLUMNS],
        ),
        "information_by_seed": aggregate(group_information, [*DESIGN_KEYS, "mode", "round", "seed"], INFORMATION_COLUMNS),
        "retention_mode_pairs": compare_replay_modes(group_information),
        "consensus_information": consensus_and_gain(rounds, group_information),
        "recall_summary": aggregate(
            probes, [*DESIGN_KEYS, "round", *(["mode"] if "mode" in probes else [])],
            ["target_count", "query_mentions_excluded", "present_count", "stored_count", "recalled_count", "recall_rate",
             "recall_rate_present", "recall_rate_absent", "probe_scored", "probe_length_hit", "probe_malformed",
             "probe_execution_failed"],
        ),
        "paired_tests": tests,
        "utility_advantages": advantages,
        "utility_crossovers": advantages[advantages["crossover_confirmed"]] if not advantages.empty else advantages,
        "trajectories": trajectory,
        "trajectory_by_seed": summarize_trajectories(trajectory, rounds),
        "error_episodes": errors,
    }
    if config.get("memory_costs"):
        grouped["memory_cost_by_seed"] = aggregate(rounds, [*DESIGN_KEYS, "round", "seed"], MEMORY_COST_COLUMNS)
        grouped["adapter_update_cost_by_seed"] = aggregate(
            tables["adapter_updates"], [*DESIGN_KEYS, "mode", "round", "seed"],
            ["source_turn_count", "token_budget", "target_tokens", "update_seconds", "checkpoint_bytes", "steps"],
        )
    if config.get("mixed_effects") and not rounds.empty:
        effects, diagnostics = mixed_effects(rounds, config)
        grouped["mixed_effects"] = effects
        (directory / "mixed_effects.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    for name, table in (tables | grouped).items():
        table_write(table, directory, name)
    generate_figures(run_dir / "figures", rounds, group_information, tests, config)
    manifest = {
        "status": "ready" if len(rounds) else "no_round_records",
        "coverage": coverage,
        "records": {name: len(table) for name, table in (tables | grouped).items()},
        "duplicate_round_records": duplicate_rounds,
        "ambiguous_rows_excluded_from_analysis": {
            "rounds": duplicate_rounds, "interventions": duplicate_interventions,
            "baselines": duplicate_baselines, "group_information": duplicate_group_information,
        },
        "config": config,
        "inference_unit": "item_id with matched seed outcomes averaged within item",
        "adjustment": "Holm within each split, comparison family, and variant. Ablation and parametric recall each pool variants in their family.",
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def consensus_and_gain(rounds: pd.DataFrame, information: pd.DataFrame) -> pd.DataFrame:
    if rounds.empty or information.empty or "agreement" not in rounds:
        return pd.DataFrame()
    keys = [*TRAJECTORY_KEYS, "round"]
    outcomes = ["correct", "agreement"] + (["confidence"] if "confidence" in rounds else [])
    current = rounds[keys + outcomes].copy()
    current[outcomes] = current[outcomes].astype(float)
    trajectory = current.groupby(TRAJECTORY_KEYS, sort=False)
    adjacent = current["round"].sub(trajectory["round"].shift()).eq(1)
    current["agreement_change"] = trajectory["agreement"].diff().where(adjacent)
    if "confidence" in current:
        current["confidence_change"] = trajectory["confidence"].diff().where(adjacent)
    online_fields = ["gain", "known_valid", "retention", "agent_mean_retention"]
    online = information[information["mode"].eq("debate")][keys + online_fields].drop_duplicates(keys)
    joined = current.merge(online, on=keys, validate="one_to_one")
    return aggregate(joined, [*DESIGN_KEYS, "round", "seed"], [
        *outcomes, "agreement_change", "confidence_change", *online_fields,
    ])
