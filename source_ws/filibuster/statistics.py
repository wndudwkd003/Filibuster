"""Paired inference with the benchmark item as the independent resampling unit."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, hstack
from scipy.stats import binomtest


BASE_KEYS = ["model", "dataset", "split", "variant"]
DESIGN_KEYS = [*BASE_KEYS, "context"]
PAIR_KEYS = ["item_id", "seed"]
REPLAY_CONTROL = ["practical_replay", "placebo_replay"]
CONTROL_ACTIONS = {"placebo_replay", "oracle_replay"}


def bootstrap_interval(values: np.ndarray, rng, repetitions: int) -> tuple[float, float]:
    if len(values) < 2:
        return np.nan, np.nan
    if np.all(values == values[0]):
        return float(values[0]), float(values[0])
    indices = rng.integers(len(values), size=(repetitions, len(values)))
    lower, upper = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    return float(lower), float(upper)


def sign_flip(values: np.ndarray, rng, repetitions: int, denominator: int | None = None) -> float:
    if len(values) < 2:
        return np.nan
    observed = abs(float(values.sum()))
    tolerance = np.finfo(float).eps * 128 * max(1.0, observed)
    nonzero = values[values != 0]
    if not len(nonzero):
        return 1.0
    if denominator:
        scaled = values * denominator
        if np.allclose(scaled, np.rint(scaled), atol=1e-10, rtol=0):
            # Seed-averaged binary differences live on an integer lattice. The exact
            # null is the distribution of the total weight assigned positive signs.
            weights = np.abs(np.rint(scaled).astype(int))
            distribution = np.ones(1)
            for weight in weights[weights > 0]:
                expanded = np.zeros(len(distribution) + weight)
                expanded[:len(distribution)] += 0.5 * distribution
                expanded[weight:] += 0.5 * distribution
                distribution = expanded
            scores = np.abs(2 * np.arange(len(distribution)) - int(weights.sum()))
            return min(1.0, float(distribution[scores >= abs(int(round(scaled.sum())))].sum()))
    if len(nonzero) <= 12:
        signs = np.array(list(product([-1, 1], repeat=len(nonzero))))
        null = np.abs((signs * nonzero).sum(axis=1))
        return float(np.mean(null >= observed - tolerance))
    signs = np.where(rng.random((repetitions, len(nonzero))) < 0.5, -1, 1)
    null = np.abs((signs * nonzero).sum(axis=1))
    return float((np.count_nonzero(null >= observed - tolerance) + 1) / (repetitions + 1))


def failed_execution(table: pd.DataFrame) -> pd.Series:
    if "execution_failed" in table:
        return table["execution_failed"].fillna(False).astype(bool)
    failed = pd.Series(False, index=table.index)
    for column in ("overflow_calls", "generation_error_calls", "before_execution_failed"):
        if column in table:
            failed |= table[column].fillna(0).ne(0)
    return failed


def paired_effect(candidate: pd.DataFrame, reference: pd.DataFrame, config: dict, *, outcome="correct") -> dict:
    candidate_failed, reference_failed = failed_execution(candidate), failed_execution(reference)
    eligible = candidate.loc[~candidate_failed, PAIR_KEYS + [outcome]].dropna()
    controls = reference.loc[~reference_failed, PAIR_KEYS + [outcome]].dropna().rename(columns={outcome: "reference"})
    pairs = eligible.merge(controls, on=PAIR_KEYS, validate="one_to_one")
    pairs["delta"] = pairs[outcome].astype(float) - pairs["reference"].astype(float)
    seed_panel = config.get("seeds") or sorted(pairs["seed"].unique())
    panel = pairs.pivot(index="item_id", columns="seed", values="delta")
    complete = panel.reindex(columns=seed_panel).dropna()
    analysis_seed = config.get("seed", 42)
    rng = np.random.default_rng(analysis_seed)
    rng_permutation = np.random.default_rng(analysis_seed + 1)
    item_deltas = complete.mean(axis=1).to_numpy()
    bootstrap = config.get("bootstrap", 2000)
    permutations = config.get("permutations", 10000)
    low, high = bootstrap_interval(item_deltas, rng, bootstrap)
    binary = outcome == "correct"
    mcnemar_seed = config.get("mcnemar_seed", seed_panel[0] if len(seed_panel) else None)
    primary_seed = pairs[binary & (pairs["seed"] == mcnemar_seed) & pairs["item_id"].isin(complete.index)]
    wins = int(primary_seed["delta"].eq(1).sum())
    losses = int(primary_seed["delta"].eq(-1).sum())
    discordant = wins + losses
    mcnemar = binomtest(wins, discordant, p=0.5).pvalue if discordant else 1.0
    return {
        "paired_items": len(complete), "paired_item_seeds": complete.size,
        "candidate_items": eligible["item_id"].nunique(),
        "reference_items": controls["item_id"].nunique(),
        "candidate_failed_item_seeds": int(candidate_failed.sum()),
        "reference_failed_item_seeds": int(reference_failed.sum()),
        "incomplete_paired_items": len(panel) - len(complete),
        "seed_count": len(seed_panel), "effect": float(item_deltas.mean()) if len(item_deltas) else np.nan,
        "ci_low": low, "ci_high": high,
        "p_permutation": sign_flip(item_deltas, rng_permutation, permutations, denominator=len(seed_panel) if binary else None),
        "permutation_method": "item_cluster_exact_sign_flip" if binary else "item_cluster_sign_flip",
        "mcnemar_seed": mcnemar_seed if binary else None, "mcnemar_pairs": len(primary_seed),
        "mcnemar_wins": wins, "mcnemar_losses": losses,
        "p_mcnemar": mcnemar if len(primary_seed) >= 2 else np.nan,
    }


def holm(values: pd.Series) -> pd.Series:
    ordered = values.dropna().sort_values(kind="stable")
    adjusted = np.maximum.accumulate(ordered.to_numpy() * np.arange(len(ordered), 0, -1))
    return pd.Series(np.minimum(adjusted, 1), index=ordered.index).reindex(values.index)


def correct_families(results: pd.DataFrame) -> pd.DataFrame:
    if not results.empty:
        variant_panel = results["variant"].mask(results["family"].isin(("ablation", "parametric_recall")), "all_variants")
        families = results.groupby(["split", "family", variant_panel], dropna=False)
        results["p_holm"] = families["p_permutation"].transform(holm)
        results["p_mcnemar_holm"] = families["p_mcnemar"].transform(holm)
    return results


def parametric_recall_comparisons(probes: pd.DataFrame, config: dict) -> list[dict]:
    design_keys = ["model", "dataset", "split", "context", "mode", "round", "probe_target_round"]
    slot_keys = [*PAIR_KEYS, "agent"]
    values = ["probe_scored", "absent_eligible_ids", "recalled_ids"]
    if not set([*design_keys, *slot_keys, *values, "variant"]).issubset(probes):
        return []
    focused = with_round_selection(probes[probes["probe_target_round"].notna()], config)
    results = []
    for design, group in focused.groupby(design_keys, sort=True):
        arms = dict(tuple(group.groupby("variant", sort=False)))
        context = dict(zip(design_keys, design))
        columns = [*slot_keys, *values]
        fixed_source = context["mode"] == "offline"
        if fixed_source and "probe_source_job" not in group:
            continue
        if fixed_source:
            columns.append("probe_source_job")
        for candidate, reference in config.get("variant_pairs", []):
            if candidate == reference or candidate not in arms or reference not in arms:
                continue
            first, second = (arms[variant].drop_duplicates(slot_keys, keep=False)[columns] for variant in (candidate, reference))
            slots = first.merge(second, on=slot_keys, suffixes=("_a", "_b"), validate="one_to_one")
            if fixed_source:
                source_matched = slots["probe_source_job_a"].notna() & slots["probe_source_job_a"].eq(slots["probe_source_job_b"])
                slots = slots.loc[source_matched]
            observed = slots.loc[slots["probe_scored_a"] & slots["probe_scored_b"]]
            opportunities = []
            for row in observed.itertuples(index=False):
                claims = set(row.absent_eligible_ids_a) & set(row.absent_eligible_ids_b)
                if claims:
                    opportunities.append({
                        "item_id": row.item_id, "seed": row.seed, "claims": len(claims),
                        "candidate_hits": len(claims.intersection(row.recalled_ids_a)),
                        "reference_hits": len(claims.intersection(row.recalled_ids_b)),
                    })
            by_item_seed = pd.DataFrame(opportunities, columns=[*PAIR_KEYS, "claims", "candidate_hits", "reference_hits"])
            counts = by_item_seed.groupby(PAIR_KEYS, as_index=False).sum()
            outcome = "matched_recall"
            treatment = counts.assign(**{outcome: counts["candidate_hits"] / counts["claims"]})
            control = counts.assign(**{outcome: counts["reference_hits"] / counts["claims"]})
            results.append({
                **context, "family": "parametric_recall", "variant": candidate, "candidate": candidate,
                "reference": reference, "paired_probe_slots": len(slots), "valid_probe_slots": len(observed),
                "matched_absent_probe_slots": len(opportunities), "shared_absent_claim_slots": int(counts["claims"].sum()),
                **paired_effect(treatment, control, config, outcome=outcome),
            })
    return results


def offline_retention_comparisons(information: pd.DataFrame, config: dict) -> list[dict]:
    if information.empty:
        return []
    reference_context = config.get("context_reference", "full_history")
    selected = with_round_selection(information[information["mode"].eq("offline")], config)
    results = []
    for values, rows in selected.groupby([*BASE_KEYS, "round"], sort=True):
        design = dict(zip([*BASE_KEYS, "round"], values))
        contexts = dict(tuple(rows.groupby("context")))
        reference = contexts.get(reference_context)
        if reference is None:
            continue
        for context, candidate in contexts.items():
            if context != reference_context:
                results.append({
                    **design, "family": "offline_retention", "context": context,
                    "candidate": context, "reference": reference_context,
                    **paired_effect(candidate, reference, config, outcome="retention"),
                })
    return results


def with_round_selection(table: pd.DataFrame, config: dict) -> pd.DataFrame:
    rounds = config.get("primary_rounds", config.get("rounds", [4, 8, 16, 32, 64]))
    return table[table["round"].isin(rounds)] if rounds else table


def round_comparisons(rounds: pd.DataFrame, baselines: pd.DataFrame, config: dict) -> list[dict]:
    if rounds.empty:
        return []
    results = []
    reference_context = config.get("context_reference", "full_history")
    focus = with_round_selection(rounds, config)
    initial = rounds[rounds["round"].eq(0)]
    beginning = dict(tuple(initial.groupby(DESIGN_KEYS, sort=False)))
    for values, candidate in focus[focus["round"].ne(0)].groupby([*DESIGN_KEYS, "round"], sort=True):
        reference = beginning.get(values[:-1])
        if reference is not None:
            results.append({
                **dict(zip([*DESIGN_KEYS, "round"], values)), "family": "round_gain",
                "candidate": f"round_{values[-1]}", "reference": "round_0", "reference_round": 0,
                **paired_effect(candidate, reference, config),
            })
    for values, group in focus.groupby([*BASE_KEYS, "round"], sort=True):
        design = dict(zip([*BASE_KEYS, "round"], values))
        by_context = dict(tuple(group.groupby("context")))
        reference = by_context.get(reference_context)
        if reference is not None:
            for context, candidate in by_context.items():
                if context != reference_context:
                    results.append({
                        **design, "family": "context", "context": context,
                        "candidate": context, "reference": reference_context,
                        **paired_effect(candidate, reference, config),
                    })
    results.extend(standard_mad_comparisons(rounds, focus, config))

    configured_baselines = config.get("baselines", [
        "single_agent", "majority_voting", "self_consistency",
        "iterative_self_refinement", "single_agent_full_information",
    ])
    if not baselines.empty:
        baselines = baselines[baselines["baseline"].isin(configured_baselines)]
        for values, group in baselines.groupby([*BASE_KEYS, "baseline"], sort=True):
            design = dict(zip([*BASE_KEYS, "baseline"], values))
            matches = focus[focus["context"].eq(reference_context)]
            for column in BASE_KEYS:
                matches = matches[matches[column].eq(design[column])]
            for round_index, candidate in matches.groupby("round"):
                matched_round = round_index if design["baseline"] in {
                    "self_consistency", "iterative_self_refinement",
                } else 0
                controls = group[group["round"].eq(matched_round)]
                if controls.empty:
                    continue
                results.append({
                    **{key: design[key] for key in BASE_KEYS}, "round": round_index,
                    "family": "baseline", "context": reference_context,
                    "candidate": reference_context, "reference": design["baseline"], "reference_round": matched_round,
                    **paired_effect(candidate, controls, config),
                })
    return [*results, *ablation_comparisons(focus, config)]


def ablation_comparisons(rounds: pd.DataFrame, config: dict) -> list[dict]:
    results = []
    specifications = [
        ("variant", "ablation", config.get("variant_pairs", []), "default"),
        ("model", "precision", config.get("model_pairs", []), None),
    ]
    for column, family, configured, default in specifications:
        explicit_pairs = [tuple(pair) for pair in configured]
        explicit_conditions = {name for pair in explicit_pairs for name in pair}
        group_fields = [field for field in [*DESIGN_KEYS, "round"] if field != column]
        for values, group in rounds.groupby(group_fields, sort=True):
            conditions = dict(tuple(group.groupby(column, sort=True)))
            default_pairs = [
                (name, default) for name in conditions
                if default is not None and name != default and name not in explicit_conditions
            ]
            for candidate, reference in [*explicit_pairs, *default_pairs]:
                if candidate in conditions and reference in conditions and candidate != reference:
                    design = dict(zip(group_fields, values))
                    design[column] = candidate
                    results.append({
                        **design, "family": family, "candidate": candidate, "reference": reference,
                        **paired_effect(conditions[candidate], conditions[reference], config),
                    })
    return results


def standard_mad_comparisons(rounds: pd.DataFrame, focus: pd.DataFrame, config: dict) -> list[dict]:
    baseline_context = config.get("context_reference", "full_history")
    baseline_variant = config.get("standard_mad_variant", "standard_mad_2")
    baseline_round = config.get("standard_mad_round", 2)
    reference = rounds[
        rounds["variant"].eq(baseline_variant) & rounds["context"].eq(baseline_context)
        & rounds["round"].eq(baseline_round)
    ]
    if reference.empty:
        return []
    selected = focus[focus["variant"].eq("default") & focus["round"].gt(baseline_round)]
    keys = ["model", "dataset", "split"]
    rows = []
    controls = dict(tuple(reference.groupby(keys)))
    for values, candidates in selected.groupby([*DESIGN_KEYS, "round"], sort=True):
        attributes = dict(zip([*DESIGN_KEYS, "round"], values))
        comparison = controls.get(tuple(attributes[key] for key in keys))
        if comparison is not None:
            rows.append({
                **attributes, "family": "standard_mad", "candidate": attributes["context"],
                "reference": baseline_variant, "reference_round": baseline_round,
                **paired_effect(candidates, comparison, config),
            })
    return rows


def contrast_costs(candidate: pd.DataFrame, reference: pd.DataFrame) -> dict:
    costs = [
        field for field in [
            "input_tokens", "output_tokens", "model_calls", "submitted_model_calls", "injection_tokens",
            "added_generation_budget", "selection_seconds",
        ] if field in candidate
    ]
    coverage = ["replay_available"] if "replay_available" in candidate else []
    columns = PAIR_KEYS + costs + coverage
    paired = candidate[columns].merge(reference[columns], on=PAIR_KEYS, suffixes=("_candidate", "_reference"),
                                     validate="one_to_one")
    budgets = {
        f"extra_{field}_vs_reference": (paired[f"{field}_candidate"] - paired[f"{field}_reference"]).mean()
        for field in costs
    }
    if coverage:
        available = paired["replay_available_candidate"].fillna(False).astype(bool)
        other_available = paired["replay_available_reference"].fillna(False).astype(bool)
        budgets.update(
            candidate_replay_coverage=available.mean(),
            reference_replay_coverage=other_available.mean(),
            pairs_with_replay_in_both=int((available & other_available).sum()),
            paired_exposure_slots=len(paired),
        )
    return budgets


def intervention_comparisons(interventions: pd.DataFrame, config: dict) -> list[dict]:
    if interventions.empty:
        return []
    results = []
    action_reference = config.get("intervention_reference", "continue")
    action_aliases = ["continue", "continue_debate", "continuation"]
    for values, group in with_round_selection(interventions, config).groupby([*DESIGN_KEYS, "round"]):
        design = dict(zip([*DESIGN_KEYS, "round"], values))
        by_action = dict(tuple(group.groupby("action")))
        eligible = next((action for action in [action_reference, *action_aliases] if action in by_action), None)
        for action, candidate in by_action.items():
            reference = candidate.drop(columns="correct").rename(columns={"before_correct": "correct"})
            reference = reference.assign(execution_failed=reference.get("before_execution_failed", False))
            results.append({
                **design, "family": "pre_post", "candidate": action, "reference": "checkpoint",
                **paired_effect(candidate, reference, config),
            })
            if eligible is not None and action != eligible:
                control = by_action[eligible]
                results.append({
                    **design, "family": "utility_control" if action in CONTROL_ACTIONS else "utility",
                    "candidate": action, "reference": eligible,
                    **paired_effect(candidate, control, config), **contrast_costs(candidate, control),
                })
        if set(REPLAY_CONTROL).issubset(by_action):
            action, control = REPLAY_CONTROL
            candidate, reference = by_action[action], by_action[control]
            results.append({
                **design, "family": "replay_control", "candidate": action, "reference": control,
                "population": "intention_to_treat",
                **paired_effect(candidate, reference, config), **contrast_costs(candidate, reference),
            })
    return results


def mixed_effects(rounds: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, dict]:
    """Bayesian binomial random intercepts for item and its model/seed trial."""
    from patsy import dmatrices
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    formula = (
        "correct ~ C(dataset) * C(model) * C(context) * log_round + C(seed)"
    )
    variant = config.get("mixed_effects_variant", "default")
    selected = with_round_selection(rounds, config)
    selected = selected[selected["variant"].eq(variant) & selected["correct"].notna() & ~failed_execution(selected)].copy()
    if selected.empty or selected["correct"].nunique() < 2:
        return pd.DataFrame(), {"status": "insufficient_outcome_variation", "formula": formula}
    selected["correct"] = selected["correct"].astype(float)
    selected["log_round"] = np.log2(selected["round"] + 1)
    for field in ("dataset", "model", "context", "seed"):
        selected[field] = pd.Categorical(selected[field])
    response, fixed = dmatrices(formula, selected, return_type="dataframe")
    blocks = []
    variance_ids = []
    for index, group in enumerate([["dataset", "item_id"], ["dataset", "item_id", "model", "seed"]]):
        codes = selected.groupby(group, sort=True).ngroup().to_numpy()
        size = int(codes.max()) + 1
        values = np.ones(len(codes))
        blocks.append(coo_matrix((values, (np.arange(len(codes)), codes)), shape=(len(codes), size)))
        variance_ids.extend([index] * size)

    random = hstack(blocks, format="csr")
    model = BinomialBayesMixedGLM(
        response.to_numpy().ravel(), fixed.to_numpy(), random, np.array(variance_ids),
        vcp_p=0.5, fep_names=list(fixed.columns), vcp_names=["item", "item_model_seed"],
    )
    size = len(fixed.columns) + 2 + random.shape[1]
    fit = model.fit_vb(
        mean=np.zeros(size), sd=np.ones(size), fit_method="L-BFGS-B",
        minim_opts={
            "maxiter": config.get("mixed_effects_iterations", 800),
            "gtol": config.get("mixed_effects_gradient_tolerance", 1e-4),
        },
    )
    converged = bool(fit.optim_retvals.success)
    effects = pd.DataFrame({
        "term": fixed.columns, "posterior_mean": fit.fe_mean, "posterior_sd": fit.fe_sd,
        "lower_credible_95": fit.fe_mean - 1.959964 * fit.fe_sd,
        "upper_credible_95": fit.fe_mean + 1.959964 * fit.fe_sd,
        "fit_converged": converged,
    })
    diagnostics = {
        "formula": formula, "variant": variant, "rows": len(selected),
        "method": "variational_bayes_logistic_mixed_effects",
        "converged": converged, "message": str(fit.optim_retvals.message),
        "random_effect_sd_median": dict(zip(["item", "item_model_seed"], np.exp(fit.vcp_mean).tolist())),
    }
    return effects, diagnostics
