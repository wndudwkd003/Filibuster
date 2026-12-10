"""Only complete jobs; item-cluster estimates and three frozen primary tests."""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from filibuster.statistics import bootstrap_interval, holm, sign_flip
from filibuster.store import write_json

KEYS=["item_id","model","seed"]
PRIMARY={
    "A1_relevant_repetition":("access",{"present_target":1,"present_distractor":-1}),
    "A2_access_x_replay":("access",{"absent_target":1,"absent_neutral":-1,"present_target":-1,"present_neutral":1}),
    "B1_wrong_cue_x_verify":("cue",{"wrong_verify":1,"wrong_consult":-1,"none_verify":-1,"none_consult":1}),
}
SECONDARY={
    "A_distractor_repetition":("access",{"present_distractor":1,"present_neutral":-1}),
    "A_missing_target_vs_distractor":("access",{"absent_target":1,"absent_distractor":-1}),
    "B_wrong_cue_cost":("cue",{"wrong_consult":1,"none_consult":-1}),
    "B_correct_cue_effect":("cue",{"correct_consult":1,"none_consult":-1}),
}
ARMS={"access":{f"{p}_{r}" for p in ("absent","present") for r in ("target","distractor","neutral")},
      "cue":{f"{c}_{t}" for c in ("none","correct","wrong") for t in ("verify","consult")}}


def load_completed(run):
    with sqlite3.connect((run.parent/"queue.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as conn:
        jobs=conn.execute("SELECT id,status,config FROM jobs WHERE experiment=?",(run.name,)).fetchall()
    rows=[]
    for job,status,_ in jobs:
        if status!="complete":
            continue
        file=run/"jobs"/job/"metrics"/"diagnostics.jsonl"
        rows.extend(json.loads(line) for line in file.read_text().splitlines())
    return jobs,pd.DataFrame(rows)


def eligible_slots(table):
    rows=[]
    for key,z in table.groupby([*KEYS,"family"]):
        family=key[-1]
        full=len(z)==len(ARMS[family]) and set(z.arm)==ARMS[family]
        matched=full and z.length_matched.all() and z.execution_ok.all() and z.request_valid.all()
        exact=matched and z.input_tokens.nunique()==1 and z.model_calls.eq(1).all() and z.generation_cap.nunique()==1 and z.seed.nunique()==1
        rows.append(dict(zip([*KEYS,"family"],key),full=bool(full),eligible=bool(exact),
                         format_ok=bool(full and z.format_ok.all())))
    return pd.DataFrame(rows)


def estimates(table,slots,expected):
    rows=[]
    for name,(family,weights) in {**PRIMARY,**SECONDARY}.items():
        z=table[table.family.eq(family)].merge(slots,on=[*KEYS,"family"],validate="many_to_one")
        z=z[z.eligible]
        panel=z.pivot(index=KEYS,columns="arm",values="correct")
        if set(weights)<=set(panel):
            x=panel[list(weights)].dropna().astype(float)
            delta=x.mul(pd.Series(weights)).sum(axis=1)
        else:
            delta=pd.Series(dtype=float)
        items=delta.groupby(level="item_id").mean().to_numpy() if len(delta) else np.array([])
        lo,hi=bootstrap_interval(items,np.random.default_rng(42),10000)
        rows.append({"contrast":name,"primary":name in PRIMARY,"eligible_slots":len(delta),
                     "expected_slots":expected,"unique_items":len(items),
                     "effect":items.mean() if len(items) else np.nan,"ci_low":lo,"ci_high":hi,
                     "raw_p":sign_flip(items,np.random.default_rng(43),100000)})
    return pd.DataFrame(rows)


def figures(table,report,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout="constrained")
    for ax,family in zip(axes,("access","cue")):
        z=table[table.family.eq(family)].groupby(["model","arm"]).correct.mean().unstack()
        if z.empty:
            continue
        values=z.to_numpy(dtype=float)
        heat=ax.imshow(values,aspect="auto",vmin=0,vmax=1,cmap="viridis")
        ax.set(xticks=range(len(z.columns)),xticklabels=z.columns,yticks=range(len(z.index)),yticklabels=z.index,title=family)
        ax.tick_params(axis="x",labelrotation=40)
        for m in range(len(z.index)):
            for n in range(len(z.columns)):
                if np.isfinite(values[m,n]):
                    ax.text(n,m,f"{values[m,n]:.0%}",ha="center",va="center",
                            color="white" if values[m,n]<.55 else "black",fontsize=8)
        fig.colorbar(heat,ax=ax,shrink=.75)
    fig.savefig(out/"arm_heatmap.png",dpi=170)
    plt.close(fig)
    primary=report[report.primary & report.ci_low.notna() & report.ci_high.notna()]
    if not primary.empty:
        fig,ax=plt.subplots(figsize=(8,3.5),layout="constrained")
        for n,row in enumerate(primary.itertuples()):
            ax.errorbar(row.effect*100,n,xerr=[[max(0,(row.effect-row.ci_low)*100)],[max(0,(row.ci_high-row.effect)*100)]],
                        fmt="o",color="#377d7b",capsize=4)
        ax.set(yticks=range(len(primary)),yticklabels=primary.contrast,xlabel="Effect (percentage points)",
               title="Primary contrasts: item-cluster 95% CI")
        ax.axvline(0,color="gray",lw=1)
        fig.savefig(out/"primary_effects.png",dpi=170)
        plt.close(fig)


def analyze(run):
    jobs,table=load_completed(run)
    plan=json.loads((run/"config.json").read_text())
    split=plan["split"]
    manifest=json.loads((run/"manifest.json").read_text())["proofwriter"]["splits"][split]
    expected=len(jobs)*manifest["count"]
    job_complete=all(status=="complete" for _,status,_ in jobs) and bool(jobs)
    out=run/"diagnostic_analysis"
    out.mkdir(exist_ok=True)
    summary={"split":split,"jobs_complete":sum(s=="complete" for _,s,_ in jobs),"jobs_total":len(jobs),
             "expected_slots_per_family":expected,"primary_correction_ready":False,"quality_gate_passed":False}
    if table.empty:
        write_json(out/"manifest.json",summary)
        return summary
    # Preserve strict complete grid and exact request/actual input equality.
    slots=eligible_slots(table)
    slots.to_csv(out/"slot_coverage.csv",index=False)
    by_model=slots.groupby(["model","family"]).agg(available=("eligible","size"),eligible=("eligible","sum"),
                    all_valid_format=("format_ok","sum")).reset_index()
    model_jobs={}
    for _,_,config in jobs:
        model=json.loads(config)["model"]
        model_jobs[model]=model_jobs.get(model,0)+1
    by_model["expected"]=by_model.model.map(model_jobs)*manifest["count"]
    by_model["coverage"]=by_model.eligible/by_model.expected
    by_model.to_csv(out/"coverage_by_model.csv",index=False)
    accuracy=table.copy()
    accuracy["correct"]=accuracy.correct.astype(float).where(accuracy.execution_ok)
    accuracy.groupby(["model","family","arm"]).agg(accuracy=("correct","mean"),available=("correct","count"),
         format_rate=("format_ok","mean"),input_tokens=("input_tokens","mean"),output_tokens=("output_tokens","mean"),
         calls=("model_calls","mean"),seconds=("wall_seconds","mean")).reset_index().to_csv(out/"arm_performance.csv",index=False)
    report=estimates(table,slots,expected)
    format_rate=table.format_ok.mean()
    # Gate requires all planned jobs, both families for every backbone and 90% coverage
    # per model/family, with 90% valid label/JSON responses overall.
    gate=job_complete and len(by_model)==2*len(model_jobs) and by_model.coverage.ge(.9).all() and format_rate>=.9
    ready=bool(split=="confirmation" and gate and report.loc[report.primary,"raw_p"].notna().all())
    report["holm_primary"]=np.nan
    if ready:
        idx=report.index[report.primary]
        report.loc[idx,"holm_primary"]=holm(report.loc[idx,"raw_p"])
    report["passes_effect_gate"]=report.primary & report.effect.ge(.05) & report.ci_low.gt(0) & report.holm_primary.lt(.05)
    report.to_csv(out/"contrasts.csv",index=False)
    figures(accuracy,report,out)
    summary.update(format_rate=float(format_rate),quality_gate_passed=bool(gate),primary_correction_ready=ready,
                   matched_slots=int(slots.eligible.sum()),observed_slots=len(slots))
    write_json(out/"manifest.json",summary)
    lines=["# 통제 실험 결과",f"- split: {split} | 완료 {summary['jobs_complete']}/{summary['jobs_total']} | 품질 게이트 {gate}",
           f"- 유효 format: {format_rate:.1%} | primary Holm 준비: {ready}",
           "", "| 대비 | 효과(pp) | 95% CI(pp) | raw p | Holm(primary) |","|---|---:|---:|---:|---:|"]
    for row in report.itertuples():
        lines.append(f"| {row.contrast} | {row.effect*100:+.1f} | [{row.ci_low*100:+.1f}, {row.ci_high*100:+.1f}] | {row.raw_p:.4g} | {row.holm_primary:.4g} |")
    (out/"findings.md").write_text("\n".join(lines)+"\n")
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    print(json.dumps(analyze(parser.parse_args().run.resolve()),indent=2))
