"""CPU-only consolidation from a finished pilot and frozen completed-job snapshots.

Run with the analysis Python environment; no live queue writes or GPU calls.
Item-cluster CIs and sign-flip tests are descriptive/post-hoc, not replacements
for the registered reviewer primary family.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from filibuster.analysis import load_table
from filibuster.statistics import bootstrap_interval, failed_execution, holm, sign_flip

KEYS = ["dataset", "model", "seed", "item_id"]
STATE = [*KEYS, "round"]
ARMS = [f"{s}_{e}_{v}" for s in ("absent", "present")
        for e in ("restore", "placebo") for v in ("shown", "masked")]


def write(frame, out, name):
    frame.to_csv(out / f"{name}.csv", index=False)
    return frame


def estimate(delta):
    item = delta.groupby("item_id").delta.mean().dropna().to_numpy()
    low, high = bootstrap_interval(item, np.random.default_rng(42), 10000)
    return dict(pairs=delta.delta.notna().sum(), items=len(item),
                effect=item.mean() if len(item) else np.nan, ci_low=low, ci_high=high,
                p_descriptive=sign_flip(item, np.random.default_rng(43), 100000))


def trajectories(rounds, out, label):
    r = rounds.loc[rounds.variant.eq("default") & rounds["round"].isin([0, 4, 8, 16])].copy()
    r["valid"] = ~failed_execution(r)
    for metric in ["correct","wrong_consensus"]:
        r[metric] = r[metric].astype(float).where(r.valid)
    groups = ["dataset", "round"]
    write(r.groupby(groups).agg(accuracy=("correct","mean"), wrong_consensus=("wrong_consensus","mean"),
          observations=("valid","size"), valid=("valid","sum")).reset_index(), out, label+"_trajectory")
    write(r.groupby(["dataset","model","context","round"]).agg(accuracy=("correct","mean"),
          wrong_consensus=("wrong_consensus","mean"), observations=("valid","size"), valid=("valid","sum")).reset_index(),
          out, label+"_trajectory_by_model")
    rows=[]
    for dataset, frame in r.groupby("dataset"):
        for metric,a,b in [("wrong_consensus",0,16),("correct",4,16),("correct",0,16)]:
            p=frame.pivot(index=[*KEYS,"context"],columns="round",values=metric)
            if {a,b} <= set(p):
                delta=(p[b]-p[a]).rename("delta").reset_index()
                rows.append(dict(dataset=dataset,contrast=f"{metric}_R{b}-R{a}",**estimate(delta)))
    z=pd.DataFrame(rows)
    z["p_holm_descriptive_family"]=z.groupby("contrast").p_descriptive.transform(holm)
    write(z,out,label+"_trajectory_effects")
    # Exact same wrong answer unanimously at every recorded round 4–16.
    rr=rounds.loc[rounds.variant.eq("default") & rounds["round"].between(4,16)].copy()
    rr["wrong_valid"]=rr.wrong_consensus.astype(bool) & ~failed_execution(rr)
    g=rr.groupby([*KEYS,"context"]).agg(rounds=("round","nunique"),wrong=("wrong_valid","all"),
             answers=("answer","nunique")).reset_index()
    g["persistent"]=g.rounds.eq(13) & g.wrong & g.answers.eq(1)
    write(g.groupby(["dataset","model","context"]).persistent.agg(["sum","count"]).reset_index(),
          out,label+"_persistent_wrong")


def pilot_summary(pilot, out):
    def table(name):
        return pd.read_parquet(pilot/"analysis"/f"{name}.parquet")
    rounds, baselines = table("rounds"),table("baselines")
    trajectories(rounds,out,"pilot")
    r=rounds.loc[rounds.context.eq("full_history")].copy()
    target=r[r.variant.eq("default") & r["round"].eq(16)].assign(arm="debate_R16")
    controls=[r[r.variant.eq("standard_mad_4") & r["round"].eq(4)].assign(arm="standard_MAD_R4")]
    for name,step in [("majority_voting",0),("self_consistency",16),("iterative_self_refinement",16),
                      ("single_agent",0),("single_agent_full_information",0)]:
        controls.append(baselines.loc[baselines.baseline.eq(name)&baselines["round"].eq(step)].assign(arm=name))
    data=pd.concat([target,*controls],ignore_index=True)
    data["correct"]=data.correct.astype(float).where(~failed_execution(data))
    write(data.groupby(["dataset","arm"]).agg(accuracy=("correct","mean"),matched_rows=("correct","count"),
        calls=("cumulative_model_calls","mean"),input_tokens=("cumulative_input_tokens","mean"),
        output_tokens=("cumulative_output_tokens","mean")).reset_index(),out,"pilot_compute")
    rows=[]
    for (ds,arm),p in data.loc[data.arm.ne("debate_R16")].groupby(["dataset","arm"]):
        x=target.loc[target.dataset.eq(ds)].copy()
        x["correct"]=x.correct.astype(float).where(~failed_execution(x))
        pairs=x[KEYS+["correct"]].merge(p[KEYS+["correct"]],on=KEYS,suffixes=("_debate","_reference"),validate="one_to_one")
        pairs["delta"]=pairs.correct_debate-pairs.correct_reference
        rows.append(dict(dataset=ds,reference=arm,**estimate(pairs)))
    write(pd.DataFrame(rows),out,"pilot_compute_effects")
    info=table("information_transitions")
    info=info.loc[info["round"].eq(16)]
    write(info.groupby(["dataset","mode","context","scope"]).agg(
        retention=("retention","mean"),known=("known_valid","mean"),present=("present_valid","mean"),
        relevance_coverage=("relevance_label_coverage","mean"),sharing=("private_sharing_rate","mean"),
        retention_n=("retention","count")).reset_index(),out,"pilot_retention_R16")
    probes=table("probes").copy()
    probes["absent"]=probes.target_count.gt(probes.present_count)
    probes["valid_absent"]=probes.absent & probes.probe_status.eq("valid")
    probes["absent_recall"]=probes.recall_rate_absent.where(probes.valid_absent)
    write(probes.groupby(["dataset","mode","context"]).agg(slots=("agent","size"),
        valid=("probe_scored","sum"),absent=("absent","sum"),valid_absent=("valid_absent","sum"),
        absent_recall=("absent_recall","mean")).reset_index(),out,"pilot_probe_coverage")
    p=table("paired_tests").assign(significant=lambda t:t.p_holm.lt(.05))
    write(p.groupby("family").agg(tests=("p_holm","size"),tested=("p_holm","count"),
        min_holm=("p_holm","min"),significant=("significant","sum")).reset_index(),out,"pilot_official_tests")


def review_summary(run,out):
    r=load_table(run,"metrics/rounds.jsonl")
    trajectories(r,out,"reviewer")
    b=load_table(run,"metrics/interventions.jsonl")
    f=b.loc[b.variant.eq("factorial")].copy()
    f["valid"]=~failed_execution(f)
    f["eligible"]=f.same_candidate_agents.gt(0)
    f["length_matched"]=f.length_matched.astype(bool)
    states=f.groupby(STATE).agg(arms=("action","nunique"),eligible=("eligible","all"),
        matched=("length_matched","all"),execution_ok=("valid","all"),same_agents=("same_candidate_agents","min")).reset_index()
    states["complete_grid"]=states.arms.eq(len(ARMS))
    states["accepted"]=states.complete_grid & states.eligible & states.matched & states.execution_ok
    write(states,out,"reviewer_factor_states")
    write(states.groupby(["dataset","model","round"]).agg(states=("arms","size"),complete_grid=("complete_grid","sum"),
        candidate_available=("eligible","sum"),length_matched=("matched","sum"),execution_ok=("execution_ok","sum"),
        accepted=("accepted","sum"),mean_eligible_agents=("same_agents","mean")).reset_index(),
        out,"reviewer_factor_coverage")
    g=b.loc[b.variant.eq("routing")].copy()
    g["valid"]=~failed_execution(g)
    g["correct"]=g.correct.astype(float).where(g.valid)
    write(g.groupby(["dataset","model","round","action"]).agg(accuracy=("correct","mean"),n=("correct","count"),
        calls=("model_calls","mean"),input_tokens=("input_tokens","mean"),output_tokens=("output_tokens","mean"),
        wall_seconds=("wall_seconds","mean"),decision_seconds=("decision_seconds","mean"),
        matched=("length_matched","mean")).reset_index(),out,"reviewer_route_costs")
    base = r.loc[r.variant.eq("default") & r.context.eq("full_history") & r["round"].isin([8,16]),STATE+["correct","wrong_consensus"]]
    base = base.rename(columns={"correct":"source_correct","wrong_consensus":"source_wrong_consensus"})
    g = g.merge(base,on=STATE,validate="many_to_one")
    g["prior_state"] = np.select([g.source_correct.astype(bool),g.source_wrong_consensus.astype(bool)],
                                 ["correct","wrong_unanimous"],default="wrong_disagreement")
    rows=[]
    for (ds,model,step,status),z in g.groupby(["dataset","model","round","prior_state"]):
        for left,right in [("independent","restore"),("independent","structured_exchange"),("adaptive","structured_exchange")]:
            pair=z.loc[z.action.isin([left,right])]
            costs=pair.groupby(KEYS).agg(ok=("length_matched","all"),inputs=("input_tokens","nunique"),
                    calls=("model_calls","nunique"),caps=("added_generation_budget","nunique"))
            valid=costs.ok & costs.inputs.eq(1) & costs.calls.eq(1) & costs.caps.eq(1)
            wide=pair.pivot(index=KEYS,columns="action",values="correct")
            if {left,right}.issubset(wide):
                wide=wide.loc[valid.reindex(wide.index).fillna(False)].dropna(subset=[left,right])
                delta=(wide[left]-wide[right]).rename("delta").reset_index()
                rows.append(dict(dataset=ds,model=model,round=step,prior_state=status,contrast=f"{left}-{right}",
                                 left_accuracy=wide[left].mean(),right_accuracy=wide[right].mean(),**estimate(delta)))
    write(pd.DataFrame(rows),out,"reviewer_route_by_prior_state")
    audits=[]
    candidates=[]
    for path in sorted(run.glob("jobs/*/interventions/forks.jsonl")):
        with path.open() as stream:
            for line in stream:
                row=json.loads(line)
                keys={key:row[key] for key in STATE}
                if row["variant"]=="routing" and row["action"] in ("adaptive","adaptive_no_restore"):
                    for wave in row["intervention"]:
                        audits.append({**keys,"policy":row["action"],"wave":wave["wave"],"chosen":wave["action"],
                                       **(wave["features"] or {})})
                if row["variant"]=="factorial" and row["action"]=="absent_restore_shown":
                    for agent in row["intervention"]:
                        c=agent["candidate"] or {}
                        candidates.append({**keys,"agent":agent["agent"],"eligible":agent["same_candidate"],
                            "candidate_id":c.get("id"),"candidate_text":c.get("text"),
                            "source_ids":json.dumps(c.get("source_ids",[])),"disclosure_turn_id":c.get("disclosure_turn_id"),
                            "raw_visible_turn_ids":json.dumps(agent["raw_visible_turn_ids"]),
                            "length_matched":agent["length_matched"]})
    audit=write(pd.DataFrame(audits),out,"reviewer_route_actions")
    write(audit.groupby(["dataset","model","round","policy","wave","chosen"]).size().rename("count").reset_index(),
        out,"reviewer_route_action_counts")
    c=write(pd.DataFrame(candidates),out,"reviewer_factor_candidates")
    # Blinded to both gold and intervention outcomes; explicit missing/available strata.
    ids=[]
    for _,x in c.groupby(["dataset","model","round","eligible"]):
        ids.extend(x.sample(min(len(x),12),random_state=42).index)
    audit=c.loc[ids].sample(frac=1,random_state=43).copy()
    samples = {(ds,item["id"]):item for ds in audit.dataset.unique()
               for item in map(json.loads,(Path("data_expanded")/ds/"main.jsonl").read_text().splitlines())}
    source_jobs = r.loc[r.variant.eq("default") & r.context.eq("full_history"),
                       ["dataset","model","seed","job_id"]].drop_duplicates()
    audit = audit.merge(source_jobs,on=["dataset","model","seed"],how="left",validate="many_to_one")
    audit["source_raw_path"]=audit.job_id.map(lambda j:str((run/"jobs"/j/"raw/agent_responses.jsonl").resolve()))
    audit["question"]=[samples[(ds,str(i))]["question"] for ds,i in zip(audit.dataset,audit.item_id)]
    audit["source_notes"]=[json.dumps(samples[(ds,str(i))]["evidence"],ensure_ascii=False)
                           for ds,i in zip(audit.dataset,audit.item_id)]
    for field in ("verified_exact_public", "relevant_to_question", "valid_absence", "reviewer_note"):
        audit[field]=""
    write(audit,out,"blinded_candidate_audit_template")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",type=Path,required=True)
    parser.add_argument("--snapshot",type=Path,required=True)
    args=parser.parse_args()
    out=args.snapshot/"analysis"
    out.mkdir(exist_ok=True)
    inventory=pd.DataFrame(json.loads((args.snapshot/"snapshot.json").read_text())["inventory"])
    write(inventory,out,"job_inventory")
    pilot_summary(args.pilot,out)
    reviewer=next((args.snapshot/"reviewer").glob("filibuster_*"))
    review_summary(reviewer,out)
    confirm=next((args.snapshot/"confirmatory").glob("filibuster_*"))
    r=load_table(confirm,"metrics/rounds.jsonl")
    r["correct"]=r.correct.astype(float).where(~failed_execution(r))
    write(r.loc[r["round"].isin([0,4,8,16])].groupby(["model","variant","seed","round"]).agg(
        accuracy=("correct","mean"),wrong_consensus=("wrong_consensus","mean"),items=("correct","count")).reset_index(),
        out,"confirmatory_early_only")
    print(out)


if __name__=="__main__":
    main()
