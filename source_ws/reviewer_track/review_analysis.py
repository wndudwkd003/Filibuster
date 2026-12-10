"""Prespecified reviewer contrasts on complete jobs only, with item-cluster inference."""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from filibuster.analysis import load_table
from filibuster.statistics import bootstrap_interval, holm, sign_flip

KEYS = ["item_id", "model", "seed"]
MODELS = 4
SEEDS = 5
PANELS = {"hiddenbench": 45, "proofwriter": 300}


def summarize(delta, label, dataset, slots, expected, *, primary=False):
    items = delta.groupby(level="item_id").mean().dropna()
    values = items.to_numpy()
    rng = np.random.default_rng(42)
    low, high = bootstrap_interval(values, rng, 10000)
    return {"dataset": dataset, "contrast": label, "primary": primary,
            "available_slots": int(slots), "expected_slots": int(expected), "panel_complete": slots == expected,
            "eligible_slots": len(delta.dropna()), "unique_items": len(items),
            "effect": values.mean() if len(values) else None, "ci_low": low, "ci_high": high,
            "p_unadjusted": sign_flip(values, np.random.default_rng(43), 100000)}


def frame(run, pattern, completed):
    table = load_table(run, pattern)
    if not table.empty:
        table = table[table.job_id.isin(completed) & table.split.eq("main")]
    return table


def assess(run):
    with sqlite3.connect(f"{(run.parent/'queue.sqlite').resolve().as_uri()}?mode=ro", uri=True) as conn:
        rows = conn.execute("SELECT id,status FROM jobs WHERE experiment=?", (run.name,)).fetchall()
    completed = {job for job, status in rows if status == "complete"}
    rounds = frame(run, "metrics/rounds.jsonl", completed)
    branches = frame(run, "metrics/interventions.jsonl", completed)
    disclosures = frame(run, "contexts/disclosure_audit.jsonl", completed)
    if not rounds.empty:
        rounds = rounds.assign(
            execution_ok=~(rounds.overflow_calls.fillna(0).gt(0) | rounds.generation_error_calls.fillna(0).gt(0)))
    if not branches.empty:
        branches = branches.assign(
            valid=~(branches.overflow_calls.fillna(0).gt(0) | branches.generation_error_calls.fillna(0).gt(0)
                    | branches.before_execution_failed.fillna(False).astype(bool)))
    output=[]
    for ds, count in PANELS.items():
        if not rounds.empty:
            selected=rounds[rounds.dataset.eq(ds)&rounds.variant.eq("default")]
            for metric, a, b in (("wrong_consensus",0,16),("correct",4,16)):
                wide=selected.assign(value=selected[metric].astype(float).where(selected.execution_ok)).pivot(
                    index=[*KEYS,"context"],columns="round",values="value")
                if {a,b}.issubset(wide):
                    delta=wide[b]-wide[a]
                    output.append(summarize(delta,f"{metric}_R{b}_minus_R{a}",ds,len(wide),count*MODELS*SEEDS*3,
                                            primary=ds=="hiddenbench" and metric=="wrong_consensus"))
            for a,b,instant in (("disclosure_early","disclosure_sham",4),
                                ("disclosure_late","disclosure_sham",8),
                                ("disclosure_early","disclosure_late",16),
                                ("disclosure_late","disclosure_sham",16)):
                z=rounds[rounds.dataset.eq(ds)&rounds.variant.isin([a,b])&rounds["round"].eq(instant)]
                if z.empty:
                    continue
                wide=z.assign(value=z.correct.astype(float).where(z.execution_ok)).pivot(index=KEYS,columns="variant",values="value")
                if {a,b}.issubset(wide):
                    delta=wide[a]-wide[b]
                    output.append(summarize(delta,f"{a}_minus_{b}_R{instant}",ds,len(wide),count*MODELS*SEEDS))
                    if not disclosures.empty:
                        audit=disclosures[disclosures.dataset.eq(ds)&disclosures.variant.isin([a,b])]
                        flags=audit.assign(ok=~audit.previously_public_any_fragment.astype(bool) & audit.note_tokens.eq(audit.sham_tokens))
                        available=flags.groupby(KEYS).agg(ok=("ok","all"),arms=("variant","nunique"),source=("source_id","nunique"))
                        eligible=available.ok & available.arms.eq(2) & available.source.eq(1)
                        conditional=delta.where(eligible.reindex(delta.index).fillna(False))
                        output.append(summarize(conditional,f"{a}_minus_{b}_R{instant}_not_previously_matched",ds,
                                                len(wide),count*MODELS*SEEDS))

        if branches.empty:
            continue
        for step in (8,16):
            f=branches[branches.dataset.eq(ds)&branches.variant.eq("factorial")&branches["round"].eq(step)]
            if not f.empty:
                grid=f.pivot(index=KEYS,columns="action",values="correct").astype(float)
                required=[f"{s}_{e}_{v}" for s in ("absent","present") for e in ("restore","placebo") for v in ("shown","masked")]
                if set(required).issubset(grid):
                    flags=f.assign(ok=f.valid & f.length_matched.astype(bool) & f.same_candidate_agents.gt(0))
                    ok=flags.groupby(KEYS).ok.all()
                    clean=grid[required].dropna()
                    eligible=clean.loc[ok.reindex(clean.index).fillna(False)]
                    absent=((eligible.absent_restore_shown-eligible.absent_placebo_shown)+
                            (eligible.absent_restore_masked-eligible.absent_placebo_masked))/2
                    present=((eligible.present_restore_shown-eligible.present_placebo_shown)+
                             (eligible.present_restore_masked-eligible.present_placebo_masked))/2
                    masked=((eligible.present_restore_masked-eligible.present_restore_shown)+
                            (eligible.present_placebo_masked-eligible.present_placebo_shown))/2
                    for label,delta in (("same_claim_access_x_replay",absent-present),
                                        ("replay_absent",absent),("replay_preincluded",present),
                                        ("mask_given_preincluded",masked)):
                        output.append(summarize(delta,f"{label}_R{step}",ds,len(grid),count*MODELS*SEEDS,
                                                primary=ds=="hiddenbench" and step==16 and label=="same_claim_access_x_replay"))
            g=branches[branches.dataset.eq(ds)&branches.variant.eq("routing")&branches["round"].eq(step)]
            if not g.empty:
                wide=g.assign(value=g.correct.astype(float).where(g.valid)).pivot(
                    index=KEYS,columns="action",values="value")
                for reference in ("structured_exchange","continue","restore","independent","request","random_action","adaptive_no_restore","stop"):
                    if {"adaptive",reference}.issubset(wide):
                        delta=wide.adaptive-wide[reference]
                        if reference != "stop":
                            pairs=g[g.action.isin(["adaptive", reference])]
                            matched=pairs.groupby(KEYS).agg(matched=("length_matched","all"),
                                input_lengths=("input_tokens","nunique"), outputs=("added_generation_budget","nunique"),
                                call_counts=("model_calls","nunique"))
                            exact=matched.matched & matched.input_lengths.eq(1) & matched.outputs.eq(1) & matched.call_counts.eq(1)
                            delta=delta.where(exact.reindex(delta.index).fillna(False))
                        output.append(summarize(delta,f"adaptive_minus_{reference}_R{step}",ds,len(wide),count*MODELS*SEEDS,
                                                primary=ds=="hiddenbench" and step==16 and reference=="structured_exchange"))
    report=pd.DataFrame(output)
    directory=run/"review_analysis"
    directory.mkdir(exist_ok=True)
    if not report.empty:
        report["p_holm_primary"]=np.nan
        primary=report[report.primary]
        if len(primary)==3 and primary.panel_complete.all() and primary.p_unadjusted.notna().all():
            report.loc[primary.index,"p_holm_primary"]=holm(primary.p_unadjusted)
        report.to_csv(directory/"contrasts.csv",index=False)
    if not branches.empty:
        route=branches[branches.variant.eq("routing")]
        if not route.empty:
            cols=["correct","model_calls","input_tokens","output_tokens","wall_seconds","decision_seconds","length_matched"]
            cols=[col for col in cols if col in route]
            route.groupby(["dataset","model","round","action"])[cols].mean().to_csv(directory/"routing_costs.csv")
        factor=branches[branches.variant.eq("factorial")]
        if not factor.empty:
            factor.groupby(["dataset","model","round","action"])[["eligible_agents","same_candidate_agents","length_matched","correct"]].mean().to_csv(directory/"factorial_coverage.csv")
    if not disclosures.empty:
        disclosures.groupby(["model","variant"])[["previously_public_exact","previously_public_any_fragment"]].mean().to_csv(directory/"disclosure_prior_exposure.csv")
    if not rounds.empty:
        quality=rounds[rounds["round"].isin([0,4,8,16,32,64])]
        quality.groupby(["dataset","model","context","variant","round"])[["parsed_answers","n_agents","parse_failures","truncated_calls","overflow_calls"]].sum().to_csv(directory/"format_quality.csv")
    (directory/"manifest.json").write_text(json.dumps({"complete_jobs":len(completed),"all_jobs":len(rows),
        "primary_correction_ready":bool(not report.empty and report.p_holm_primary.notna().sum()==3),
        "primarys":["wrong_consensus_R16_minus_R0","same_claim_access_x_replay_R16","adaptive_minus_structured_exchange_R16"]},indent=2)+"\n")
    print(directory)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    assess(parser.parse_args().run.resolve())
