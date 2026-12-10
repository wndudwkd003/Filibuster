"""Paired recovery/stability and compute cost for frozen-state TTA."""
import argparse
import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from filibuster.statistics import bootstrap_interval,holm,sign_flip
from filibuster.store import write_json

KEYS=["item_id","model","seed"]
ARMS={"frozen","text_replay","raw_tta","selective_tta"}
PRIMARY=[("persistent_wrong","selective_tta","raw_tta"),("source_correct","selective_tta","raw_tta")]


def read(run):
    with sqlite3.connect((run.parent/"queue.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as c:
        jobs=c.execute("SELECT id,status,config FROM jobs WHERE experiment=?",(run.name,)).fetchall()
    rows=[]
    for job,status,_ in jobs:
        if status=="complete":
            rows.extend(json.loads(s) for s in (run/"jobs"/job/"metrics/tta.jsonl").read_text().splitlines())
    return jobs,pd.DataFrame(rows)


def pairs_for(t):
    audit=[]
    for key,g in t.groupby(KEYS):
        full=len(g)==4 and set(g.arm)==ARMS
        valid=full and g.execution_ok.all() and g.matched.all() and g.source_execution_ok.all()
        valid=bool(valid and g.model_calls.eq(3).all() and g.input_tokens.nunique()==1)
        grade=g.set_index("arm")
        updates=False
        if full:
            raw,selective=grade.loc["raw_tta"],grade.loc["selective_tta"]
            updates=raw["training_tokens"]==selective["training_tokens"] and raw["gradient_steps"]==selective["gradient_steps"]
            raw_updates={u["agent"]:(u["steps"],u["target_tokens"]) for u in raw["updates"]}
            sel_updates={u["agent"]:(u["steps"],u["target_tokens"]) for u in selective["updates"]}
            updates=bool(updates and len(raw_updates)==3 and raw_updates==sel_updates)
            # Exactly the same inference request to all three non-text conditions;
            # per-agent recorded lengths/caps/seeds must also agree for text.
            prompt_valid=all(len(a["input_tokens"])==4 and len(set(a["input_tokens"].values()))==1
                              and len(set(a["caps"].values()))==1 and len(set(a["seeds"].values()))==1
                              and a["matched"] for a in raw["agents"])
            valid=bool(valid and prompt_valid)
        audit.append(dict(zip(KEYS,key),pair_ok=bool(valid and updates),format_ok=bool(full and g.format_ok.all()),
             eligible_agents=int(g.eligible_agents.iloc[0]),missing_agents=int(g.missing_agents.iloc[0]),
             persistent_wrong=bool(g.persistent_wrong.iloc[0]),source_correct=bool(g.source_correct.iloc[0]),
             source_wrong_consensus=bool(g.source_wrong_consensus.iloc[0])))
    return pd.DataFrame(audit)


def estimate(values):
    item=values.groupby(level="item_id").mean().dropna().to_numpy()
    lo,hi=bootstrap_interval(item,np.random.default_rng(42),10000)
    return {"slots":int(values.notna().sum()),"items":len(item),"effect":item.mean() if len(item) else np.nan,
            "ci_low":lo,"ci_high":hi,"raw_p":sign_flip(item,np.random.default_rng(43),100000)}


def contrasts(p):
    groups={"all":p,"persistent_wrong":p[p.persistent_wrong],"source_correct":p[p.source_correct],
            "matched_training_eligible":p[p.eligible_agents.gt(0)],"missing_claim":p[p.missing_agents.gt(0)]}
    rows=[]
    for state,z in groups.items():
        for left,right in [("raw_tta","frozen"),("selective_tta","frozen"),("text_replay","frozen"),
                            ("selective_tta","raw_tta"),("selective_tta","text_replay")]:
            delta=(z[left]-z[right]).where(z.pair_ok)
            rows.append(dict(state=state,candidate=left,reference=right,primary=(state,left,right) in PRIMARY,**estimate(delta)))
    return pd.DataFrame(rows)


def analyze(run):
    jobs,t=read(run)
    plan=json.loads((run/"config.json").read_text())
    split=plan["split"]
    count=json.loads((run/"manifest.json").read_text())["hiddenbench"]["splits"][split]["count"]
    capacity={}
    for _,_,conf in jobs:
        job=json.loads(conf)
        n=min(count,job.get("sample_limit",count))
        capacity[job["model"]]=capacity.get(job["model"],0)+n
    complete=bool(jobs and all(status=="complete" for _,status,_ in jobs))
    out=run/"tta_analysis"
    out.mkdir(exist_ok=True)
    summary={"split":split,"jobs_complete":sum(s=="complete" for _,s,_ in jobs),"jobs_total":len(jobs),
             "expected_cases":sum(capacity.values()),"quality_gate_passed":False,"primary_correction_ready":False}
    if t.empty:
        write_json(out/"manifest.json",summary)
        return summary
    flags=pairs_for(t)
    flags.to_csv(out/"pair_coverage.csv",index=False)
    by=flags.groupby("model").agg(states=("pair_ok","size"),matched=("pair_ok","sum"),valid_format=("format_ok","sum"),
            eligible_states=("eligible_agents",lambda x:x.gt(0).sum()),eligible_agents=("eligible_agents","sum"),
            missing_states=("missing_agents",lambda x:x.gt(0).sum())).reset_index()
    by["expected"]=by.model.map(capacity)
    by["match_rate"]=by.matched/by.expected
    by.to_csv(out/"coverage_by_model.csv",index=False)
    t["correct"]=t.correct.astype(float).where(t.execution_ok)
    p=flags.set_index(KEYS).join(t.pivot(index=KEYS,columns="arm",values="correct"))
    p.to_csv(out/"paired_states.csv")
    report=contrasts(p)
    # Require an actual trained update in each backbone for the smoke/quality gate.
    actual_updates=t[t.arm.eq("selective_tta")].groupby("model").gradient_steps.sum()
    gate=bool(complete and len(by)==len(capacity) and by.match_rate.ge(.90).all() and t.format_ok.mean()>=.90
              and len(actual_updates)==len(capacity) and actual_updates.gt(0).all())
    pr=report[report.primary]
    ready=bool(split=="main" and gate and len(pr)==2 and pr["items"].ge(15).all() and pr.raw_p.notna().all())
    report["holm_primary"]=np.nan
    if ready:
        report.loc[pr.index,"holm_primary"]=holm(pr.raw_p)
    report.to_csv(out/"contrasts.csv",index=False)
    by_model=[]
    for model in sorted(p.index.get_level_values("model").unique()):
        for o in contrasts(p[p.index.get_level_values("model")==model]).to_dict("records"):
            by_model.append({"model":model,**o})
    pd.DataFrame(by_model).to_csv(out/"contrasts_by_model.csv",index=False)
    paired=t.merge(flags[KEYS+["pair_ok"]],on=KEYS,validate="many_to_one")
    paired=paired[paired.pair_ok].copy()
    paired["compute_seconds"]=paired.wall_seconds+paired.update_seconds
    if not paired.empty:
        paired.groupby(["model","arm"]).agg(accuracy=("correct","mean"),cases=("correct","count"),
            input_tokens=("input_tokens","mean"),output_tokens=("output_tokens","mean"),
            generation_seconds=("wall_seconds","mean"),update_seconds=("update_seconds","mean"),
            compute_seconds=("compute_seconds","mean"),target_tokens=("training_tokens","mean"),
            gradient_steps=("gradient_steps","mean"),
            missing_claims=("missing_claim_total","sum"),reproduced_missing=("missing_claim_reproduced","sum")).to_csv(out/"performance_cost.csv")
    summary.update(quality_gate_passed=gate,primary_correction_ready=ready,matched_cases=int(flags.pair_ok.sum()),
                   observed_cases=len(flags),format_rate=float(t.format_ok.mean()),eligible_cases=int(flags.eligible_agents.gt(0).sum()))
    write_json(out/"manifest.json",summary)
    lines=["# 고정 R16 TTA 비교",f"- 완료 {summary['jobs_complete']}/{len(jobs)}; quality gate {gate}; primary Holm ready {ready}",
           "", "| 상태 | 비교 | 고유 문항 | 효과(%p) | 95% CI | raw p | Holm |","|---|---|---:|---:|---:|---:|---:|"]
    for row in report.itertuples():
        lines.append(f"| {row.state} | {row.candidate}−{row.reference} | {row.items} | {row.effect*100:+.1f} | [{row.ci_low*100:+.1f},{row.ci_high*100:+.1f}] | {row.raw_p:.4g} | {row.holm_primary:.4g} |")
    (out/"findings.md").write_text("\n".join(lines)+"\n")
    plot(report,out)
    return summary


def plot(report,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z=report[report.state.isin(["persistent_wrong","source_correct"])].dropna(subset=["effect","ci_low","ci_high"])
    if z.empty:
        return
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout="constrained")
    for ax,state in zip(axes,("persistent_wrong","source_correct")):
        q=z[z.state.eq(state)]
        for i,row in enumerate(q.itertuples()):
            ax.errorbar(100*row.effect,i,xerr=[[max(0,100*(row.effect-row.ci_low))],[max(0,100*(row.ci_high-row.effect))]],fmt="o",color="#367d78",capsize=4)
        ax.axvline(0,color="gray",lw=1)
        ax.set(yticks=range(len(q)),yticklabels=[f"{a} - {b}" for a,b in zip(q.candidate,q.reference)],
               xlabel="Effect (%p)",title=state)
    fig.savefig(out/"recovery_stability.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    print(json.dumps(analyze(parser.parse_args().run.resolve()),indent=2))
