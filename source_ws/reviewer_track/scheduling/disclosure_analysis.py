"""Paired early/late/sham analysis for the existing 36-job disclosure panel."""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from filibuster.statistics import bootstrap_interval,holm,sign_flip,failed_execution
from filibuster.store import write_json

KEYS=["item_id","model","seed"]
ARMS={"disclosure_early","disclosure_late","disclosure_sham"}
CONTRASTS=[("disclosure_early","disclosure_sham",4),("disclosure_late","disclosure_sham",8),
           ("disclosure_early","disclosure_late",16),("disclosure_late","disclosure_sham",16)]


def read_core(run):
    with sqlite3.connect((run.parent/"queue.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as conn:
        jobs=[(i,s,json.loads(c)) for i,s,c in conn.execute("SELECT id,status,config FROM jobs WHERE experiment=?",(run.name,))]
    jobs=[(i,s,c) for i,s,c in jobs if c["dataset"]=="hiddenbench" and c["variant"] in ARMS]
    records={}
    for kind,path in [("rounds","metrics/rounds.jsonl"),("audit","contexts/disclosure.jsonl")]:
        rows=[]
        for job,status,_ in jobs:
            if status=="complete":
                rows.extend(json.loads(line) for line in (run/"jobs"/job/path).read_text().splitlines())
        records[kind]=pd.DataFrame(rows)
    return jobs,records


def analyze(run,out):
    jobs,records=read_core(run)
    out.mkdir(parents=True,exist_ok=True)
    r=records["rounds"]
    a=records["audit"]
    expected=len(jobs)//3*45
    complete=bool(jobs and all(s=="complete" for _,s,_ in jobs))
    if r.empty:
        return
    audit=(a[a["round"].ge(4)].groupby([*KEYS,"variant"]).agg(source=("source_id","first"),
               owner=("original_owner","first"),steps=("round","nunique"),
               injection_tokens=("target_tokens","first")).reset_index())
    audit.to_csv(out/"source_audit.csv",index=False)
    # Match actual injected tokens for each recipient throughout the contrasted
    # trajectories. Whole input lengths are allowed to differ with generated history.
    rows=[]
    for left,right,step in CONTRASTS:
        arms=r[r.variant.isin([left,right])&r["round"].eq(step)]
        if arms.variant.nunique()!=2:
            continue
        aa=a[a.variant.isin([left,right])&a["round"].between(4,step)].copy()
        aa["token_map"]=aa.injection_tokens_by_agent.map(lambda x:json.dumps(x,sort_keys=True))
        flags=aa.groupby([*KEYS,"round"]).agg(arms=("variant","nunique"),sources=("source_id","nunique"),
                       owners=("original_owner","nunique"),token_maps=("token_map","nunique"))
        flags["ok"]=flags.arms.eq(2)&flags.sources.eq(1)&flags.owners.eq(1)&flags.token_maps.eq(1)
        coverage=flags.groupby(KEYS).agg(ok=("ok","all"),steps=("ok","size"))
        exact=coverage.ok&coverage.steps.eq(step-3)
        for metric in ("correct","wrong_consensus"):
            z=arms.assign(value=arms[metric].astype(float).where(~failed_execution(arms)))
            wide=z.pivot(index=KEYS,columns="variant",values="value")
            raw_delta=wide[left]-wide[right]
            for population,delta in [("ITT",raw_delta),("same_source_and_injection_tokens",raw_delta.where(exact.reindex(raw_delta.index).fillna(False)))]:
                values=delta.groupby(level="item_id").mean().dropna().to_numpy()
                low,high=bootstrap_interval(values,np.random.default_rng(42),10000)
                rows.append({"candidate":left,"reference":right,"round":step,"metric":metric,"population":population,
                             "available_slots":len(wide),"eligible_slots":int(delta.notna().sum()),"expected_slots":expected,
                             "unique_items":len(values),"effect":values.mean() if len(values) else np.nan,
                             "ci_low":low,"ci_high":high,"raw_p":sign_flip(values,np.random.default_rng(43),100000)})
    report=pd.DataFrame(rows)
    if not report.empty:
        report["holm_ITT"]=np.nan
        itt=report[report.population.eq("ITT")]
        if complete and len(itt)==8 and itt.available_slots.eq(expected).all() and itt.raw_p.notna().all():
            report.loc[itt.index,"holm_ITT"]=holm(itt.raw_p)
        report.to_csv(out/"contrasts.csv",index=False)
    r.groupby(["model","variant","round"])[["correct","wrong_consensus"]].mean().to_csv(out/"trajectory.csv")
    write_json(out/"manifest.json",{"core_complete":complete,"core_jobs":len(jobs),"complete_jobs":sum(s=="complete" for _,s,_ in jobs),
               "expected_slots":expected,"holm_family":"Eight ITT contrasts; frozen during unfinished Main; secondary item-cluster analysis",
               "treatment":"Repeated injection after release; not one-shot disclosure. Source and injection-length matched sensitivity."})
    print(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    analyze(args.run.resolve(),args.output.resolve())
