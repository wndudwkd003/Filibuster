"""Export shareable aggregate statistics from completed experiment records."""

import argparse
import csv
import json
import random
import shutil
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from filibuster.store import unpack

WORKSPACE = Path(__file__).resolve().parents[2]
RUNS = WORKSPACE/"source_ws/runs"
REVIEW = RUNS/"reviewer_accept_gpu01_20261204/queue"
DISCLOSURE = RUNS/"restart_gpu23_20261125_174248"
PULSE = RUNS/"short_findings_s1_20261208/queue/filibuster_s1_pulse_main/pulse_analysis"
FROZEN = RUNS/"consolidated_20261209_114327/analysis"
ROUNDS = (0,4,8,16)
ARMS = ("disclosure_sham","disclosure_early","disclosure_late")


def dump(path,rows):
    with path.open("w",newline="",encoding="utf-8") as out:
        fields=list(rows[0]) if rows else []
        writer=csv.DictWriter(out,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def queue(root,experiment):
    with sqlite3.connect((root/"queue.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as db:
        rows=db.execute("SELECT id,status,config FROM jobs WHERE experiment=?",(experiment,)).fetchall()
    return [(jid,status,json.loads(conf)) for jid,status,conf in rows]


def checkpoints(root,experiment,jid):
    p=root/experiment/"jobs"/jid/"checkpoints.sqlite"
    with sqlite3.connect(p.resolve().as_uri()+"?mode=ro",uri=True) as db:
        return {(item,step):unpack(payload)["metrics"] for item,step,payload in db.execute(
            "SELECT item,step,payload FROM checkpoints WHERE kind='debate'")}


def item_effect(pairs):
    grouped=defaultdict(list)
    for item,delta in pairs:
        grouped[item].append(delta)
    xs=[sum(grouped[i])/len(grouped[i]) for i in sorted(grouped)]
    n=len(xs)
    rng=random.Random(42)
    samples=sorted(sum(rng.choices(xs,k=n))/n for _ in range(10000))
    rng=random.Random(43)
    observed=abs(sum(xs))
    extreme=sum(abs(sum(x if rng.getrandbits(1) else -x for x in xs))>=observed-1e-12
                for _ in range(100000))
    return {"items":n,"effect":sum(xs)/n,"ci_low":samples[249],
            "ci_high":samples[9749],"raw_p":(extreme+1)/100001}


def summarize(records,model,round_no):
    return {"model":model,"round":round_no,"slots":len(records),
            "accuracy":sum(bool(m["correct"]) for m in records)/len(records),
            "wrong_unanimity":sum(bool(m["wrong_consensus"]) for m in records)/len(records)}


def full_history(out):
    exp="filibuster_accept_main_4090"
    jobs=[(jid,s,j) for jid,s,j in queue(REVIEW,exp)
          if j["dataset"]=="hiddenbench" and j["mode"]=="debate"
          and j["variant"]=="default" and j["context"]=="full_history"
          and j["debate"]["max_rounds"]==16]
    values={}
    persistent=Counter()
    for jid,s,j in jobs:
        if s!="complete":
            continue
        per=checkpoints(REVIEW,exp,jid)
        model,seed=j["model"],j["seed"]
        items=sorted({i for i,t in per})
        for i in items:
            path=[per[i,t] for t in range(4,17)]
            if all(m["wrong_consensus"] and not m["overflow_calls"] and not m["generation_error_calls"]
                   and m["valid_answers"]==m["n_agents"] for m in path) and len({m["answer"] for m in path})==1:
                persistent[model]+=1
            for t in ROUNDS:
                values[i,model,seed,t]=per[i,t]
    models=sorted({m for i,m,s,t in values})
    rows=[summarize([v for (i,m,s,t),v in values.items() if t==r and (model=="all" or m==model)],
                    model,r) for model in ["all",*models] for r in ROUNDS]
    dump(out/"full_history_trajectory.csv",rows)
    dump(out/"persistent_consensus.csv",[
        {"model":m,"persistent_slots":sum(persistent.values()) if m=="all" else persistent[m],
         "total_slots":next(x["slots"] for x in rows if x["model"]==m and x["round"]==16)}
        for m in ["all",*models]])
    effects=[]
    for a,b,k in [(0,16,"wrong_consensus"),(4,16,"wrong_consensus"),(4,16,"correct")]:
        pairs=[(i,int(values[i,m,s,b][k])-int(v[k])) for (i,m,s,t),v in values.items() if t==a]
        effects.append({"metric":k,"earlier_round":a,"later_round":b,**item_effect(pairs)})
    dump(out/"full_history_effects.csv",effects)
    return dict(Counter(s for _,s,_ in jobs))


def disclosure(out):
    exp="filibuster_confirmatory_4090"
    jobs=[(jid,s,j) for jid,s,j in queue(DISCLOSURE,exp)
          if j["dataset"]=="hiddenbench" and j["variant"] in ARMS]
    values={}
    for jid,s,j in jobs:
        if s=="complete":
            for (item,t),m in checkpoints(DISCLOSURE,exp,jid).items():
                if t in (4,8,16):
                    values[item,j["model"],j["seed"],t,j["variant"]]=m
    table=[]
    contrasts=[]
    for t in (4,8,16):
        keys=sorted({(i,m,s) for i,m,s,r,a in values if r==t
                     and all((i,m,s,t,arm) in values for arm in ARMS)})
        for a in ARMS:
            summary=summarize([values[i,m,s,t,a] for i,m,s in keys],"all",t)
            table.append({"condition":a,**summary})
        for a,b in [(ARMS[1],ARMS[0]),(ARMS[2],ARMS[0]),(ARMS[2],ARMS[1])]:
            for k in ("correct","wrong_consensus"):
                pairs=[(i,int(values[i,m,s,t,a][k])-int(values[i,m,s,t,b][k])) for i,m,s in keys]
                contrasts.append({"candidate":a,"reference":b,"round":t,"metric":k,
                                  "slots":len(keys),**item_effect(pairs)})
    dump(out/"disclosure_matched_trajectory.csv",table)
    dump(out/"disclosure_matched_effects.csv",contrasts)
    return dict(Counter(s for _,s,_ in jobs))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    status={"time_kst":datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
            "full_history":full_history(out),"disclosure":disclosure(out),
            "routing_factorial_snapshot":"2026-12-09 11:43 KST",
            "statistical_note":"Item-weighted post-hoc bootstrap and two-sided sign-flip; reported raw p values."}
    for name in ("routing_recovery_harm.csv","routing_state_paired_effects_posthoc.csv",
                 "routing_recovery_complementarity.csv","factorial_replay_state_recovery.csv",
                 "pilot_trajectory.csv","pilot_compute.csv","pilot_retention_R16.csv"):
        shutil.copy2(FROZEN/name,out/name)
    for name in ("contrasts.csv","arm_performance.csv","by_model.csv","coverage_by_model.csv"):
        shutil.copy2(PULSE/name,out/("single_evidence_"+name))
    final_disclosure=RUNS/"finite_budget_20261207/disclosure_completed/disclosure_analysis/contrasts.csv"
    if status["disclosure"].get("complete")==36 and final_disclosure.exists():
        shutil.copy2(final_disclosure,out/"disclosure_final_holm_contrasts.csv")
    status["single_evidence"]=json.loads((PULSE/"manifest.json").read_text())
    tta=RUNS/"tta_recovery_20261209/queue"
    status["tta_smoke"]=dict(Counter(s for _,s,_ in queue(tta,"filibuster_tta_recovery_smoke")))
    status["tta_main"]=dict(Counter(s for _,s,_ in queue(tta,"filibuster_tta_recovery_main")))
    (out/"snapshot.json").write_text(json.dumps(status,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(status,ensure_ascii=False))


if __name__=="__main__":
    main()
