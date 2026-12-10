"""S1 fixed two-contrast family, paired by item/backbone/seed, completed jobs only."""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from filibuster.statistics import bootstrap_interval, holm, sign_flip
from filibuster.store import write_json

KEYS=["item_id","model","seed"]
STATE=[*KEYS,"round"]


def infer(delta):
    values=delta.groupby(level="item_id").mean().dropna().to_numpy()
    lo,hi=bootstrap_interval(values,np.random.default_rng(42),10000)
    return {"slots":int(delta.notna().sum()),"items":len(values),"effect":float(values.mean()) if len(values) else np.nan,
            "ci_low":lo,"ci_high":hi,"raw_p":sign_flip(values,np.random.default_rng(43),100000)}


def load(run):
    with sqlite3.connect((run.parent/"queue.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as c:
        jobs=c.execute("SELECT id,status,config FROM jobs WHERE experiment=?",(run.name,)).fetchall()
    rows=[]
    for job,status,_ in jobs:
        if status=="complete":
            with (run/"jobs"/job/"metrics/pulse.jsonl").open() as stream:
                rows.extend(json.loads(line) for line in stream)
    return jobs,pd.DataFrame(rows)


def assess_pairs(table):
    flags=[]
    for key,g in table.groupby(STATE):
        full=len(g)==2 and set(g.arm)=={"pulse","sham"}
        same=full and g.source_id.nunique()==1 and g.history_id.nunique()==1
        matched=same and g.matched.all() and g.execution_ok.all() and g.source_execution_ok.all()
        agent_contract=all(len(agents)==3 and sum(a["recipient"] for a in agents)==2 and
            all(a["request_valid"] and a["length_matched"] and len(set(a["input_tokens"].values()))==1
                and len(set(a["seeds"].values()))==1 and len(set(a["caps"].values()))==1
                and (a["recipient"] or a["same_owner_request"]) for a in agents)
            for agents in g.agents)
        matched=matched and agent_contract and g.model_calls.eq(3).all() and g.input_tokens.nunique()==1
        flags.append(dict(zip(STATE,key),pair_ok=bool(matched),format_pair_ok=bool(full and g.format_ok.all()),
                          persistent_wrong=bool(g.persistent_wrong.all()),source_correct=bool(g.source_correct.all()),
                          source_wrong_consensus=bool(g.source_wrong_consensus.all()),
                          no_detected_prior_exposure=bool(g.no_detected_prior_exposure.all()),
                          source_id=g.source_id.iloc[0]))
    return pd.DataFrame(flags)


def contrast_table(pairs):
    rows=[]
    def add(label,delta,primary=False):
        rows.append({"contrast":label,"primary":primary,**infer(delta)})
    persistent=pairs[pairs.persistent_wrong]
    for step in (4,16):
        z=pairs.xs(step,level="round")
        add(f"ITT_R{step}",z.delta)
        add(f"wrong_consensus_R{step}",z.delta.where(z.source_wrong_consensus))
        add(f"source_correct_R{step}",z.delta.where(z.source_correct))
        add(f"not_detected_public_R{step}",z.delta.where(z.no_detected_prior_exposure))
        add(f"detected_public_R{step}",z.delta.where(~z.no_detected_prior_exposure))
        add(f"persistent_R{step}",z.delta.where(z.persistent_wrong),primary=step==16)
        add(f"persistent_R{step}_strict_format",z.delta.where(z.persistent_wrong & z.format_pair_ok))
    wide=persistent.reset_index().pivot(index=KEYS,columns="round",values="delta")
    sources=persistent.reset_index().pivot(index=KEYS,columns="round",values="source_id")
    if {4,16}<=set(wide):
        add("persistent_age_interaction_R16_minus_R4",(wide[16]-wide[4]).where(sources[16].eq(sources[4])),primary=True)
    else:
        add("persistent_age_interaction_R16_minus_R4",pd.Series(index=pd.MultiIndex.from_arrays([[],[],[]],names=KEYS),dtype=float),primary=True)
    return pd.DataFrame(rows)


def analyze(run):
    jobs,t=load(run)
    plan=json.loads((run/"config.json").read_text())
    split=plan["split"]
    manifest=json.loads((run/"manifest.json").read_text())["hiddenbench"]["splits"][split]
    models={}
    expected=0
    for _,_,conf in jobs:
        job=json.loads(conf)
        n=min(manifest["count"],job.get("sample_limit",manifest["count"]))
        expected+=n
        models[job["model"]]=models.get(job["model"],0)+n
    complete=bool(jobs and all(s=="complete" for _,s,_ in jobs))
    out=run/"pulse_analysis"
    out.mkdir(exist_ok=True)
    summary={"split":split,"jobs_complete":sum(s=="complete" for _,s,_ in jobs),"jobs_total":len(jobs),
             "expected_slots_per_round":expected,"quality_gate_passed":False,"primary_correction_ready":False}
    if t.empty:
        write_json(out/"manifest.json",summary)
        return summary
    flags=assess_pairs(t)
    flags.to_csv(out/"pair_coverage.csv",index=False)
    coverage=flags.groupby(["model","round"]).agg(observed=("pair_ok","size"),matched=("pair_ok","sum"),
              format_ok=("format_pair_ok","sum")).reset_index()
    coverage["expected"]=coverage.model.map(models)
    coverage["match_rate"]=coverage.matched/coverage.expected
    coverage.to_csv(out/"coverage_by_model.csv",index=False)
    t["correct"]=t.correct.astype(float).where(t.execution_ok)
    # Form paired grids only from valid states; retain excluded state rows with NaN.
    wide=t.pivot(index=STATE,columns="arm",values="correct")
    pairs=flags.set_index(STATE).join(wide,validate="one_to_one")
    pairs["delta"]=(pairs.pulse-pairs.sham).where(pairs.pair_ok)
    pairs.to_csv(out/"paired_states.csv")
    report=contrast_table(pairs)
    primary=report[report.primary]
    matched_quality=complete and len(coverage)==2*len(models) and coverage.match_rate.ge(.90).all()
    format_quality=t.format_ok.mean()>=.90
    gate=bool(matched_quality and format_quality)
    ready=bool(split=="main" and gate and len(primary)==2 and primary["items"].ge(25).all() and primary.raw_p.notna().all())
    report["holm_primary"]=np.nan
    if ready:
        report.loc[primary.index,"holm_primary"]=holm(primary.raw_p)
    report["passes_positive_recovery"]=report.contrast.eq("persistent_R16") & report.effect.ge(.05) & report.ci_low.gt(0) & report.holm_primary.lt(.05)
    report["age_equivalence_95ci_within_5pp"]=bool(ready) & report.contrast.eq("persistent_age_interaction_R16_minus_R4") & report.ci_low.gt(-.05) & report.ci_high.lt(.05)
    report.to_csv(out/"contrasts.csv",index=False)
    rows=[]
    for model in sorted(pairs.index.get_level_values("model").unique()):
        z=pairs[pairs.index.get_level_values("model")==model]
        for row in contrast_table(z).itertuples(index=False):
            rows.append({"model":model,**row._asdict()})
    pd.DataFrame(rows).to_csv(out/"by_model.csv",index=False)
    loo=[]
    present_models=sorted(pairs.index.get_level_values("model").unique())
    if len(present_models)>1:
        for model in present_models:
            z=pairs[pairs.index.get_level_values("model")!=model]
            for row in contrast_table(z).itertuples(index=False):
                if row.primary:
                    loo.append({"held_out_model":model,**row._asdict()})
    pd.DataFrame(loo).to_csv(out/"leave_one_model_out.csv",index=False)
    # Descriptive actual accuracy and cost in paired eligible slots by arm.
    valid=t.merge(flags[STATE+["pair_ok"]],on=STATE,validate="many_to_one")
    valid=valid[valid.pair_ok]
    if not valid.empty:
        valid.groupby(["model","round","arm"]).agg(accuracy=("correct","mean"),n=("correct","count"),
               tokens=("input_tokens","mean"),output_tokens=("output_tokens","mean"),calls=("model_calls","mean"),
               seconds=("wall_seconds","mean")).to_csv(out/"arm_performance.csv")
    summary.update(quality_gate_passed=gate,primary_correction_ready=ready,format_rate=float(t.format_ok.mean()),
                   matched_slots=int(flags.pair_ok.sum()),observed_slots=len(flags),
                   persistent_states=int(flags.persistent_wrong.sum()),primary_family=["persistent_R16","persistent_age_interaction_R16_minus_R4"])
    write_json(out/"manifest.json",summary)
    lines=["# S1 단일 노출 대응 결과",f"- 완료 {summary['jobs_complete']}/{len(jobs)}; split {split}; match/format gate {gate}",
           f"- primary correction ready: {ready}; 유효 paired states {summary['matched_slots']}/{expected*2}",
           "", "| 대비 | 문항/슬롯 | 효과(pp) | 95% CI(pp) | raw p | Holm(primary) |","|---|---:|---:|---:|---:|---:|"]
    for row in report.itertuples():
        lines.append(f"| {row.contrast} | {row.items}/{row.slots} | {100*row.effect:+.1f} | [{100*row.ci_low:+.1f},{100*row.ci_high:+.1f}] | {row.raw_p:.4g} | {row.holm_primary:.4g} |")
    (out/"findings.md").write_text("\n".join(lines)+"\n")
    plot(report,out)
    return summary


def plot(report,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected=report[report.contrast.isin(["persistent_R4","persistent_R16","persistent_age_interaction_R16_minus_R4"])]
    selected=selected.dropna(subset=["effect","ci_low","ci_high"])
    if selected.empty:
        return
    fig,ax=plt.subplots(figsize=(8,3.5),layout="constrained")
    for i,row in enumerate(selected.itertuples()):
        ax.errorbar(row.effect*100,i,xerr=[[max(0,(row.effect-row.ci_low)*100)],[max(0,(row.ci_high-row.effect)*100)]],
                    fmt="o",color="#347677",capsize=4)
    ax.axvline(0,color="gray",lw=1)
    ax.set(yticks=range(len(selected)),yticklabels=selected.contrast,xlabel="Paired effect (percentage points)",
           title="Evidence pulse: item-cluster 95% CI")
    fig.savefig(out/"effects.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    print(json.dumps(analyze(parser.parse_args().run.resolve()),indent=2))
