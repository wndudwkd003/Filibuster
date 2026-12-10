"""Plot the frozen descriptive findings without touching the live runs."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(root):
    tables=root/"analysis"
    pilot=pd.read_csv(tables/"pilot_trajectory.csv")
    main=pd.read_csv(tables/"reviewer_trajectory.csv")
    contrasts=pd.read_csv(next((root/"reviewer").glob("filibuster_*"))/"review_analysis/contrasts.csv")
    route=pd.read_csv(tables/"reviewer_route_costs.csv")
    fig,axes=plt.subplots(1,3,figsize=(15,4.6),layout="constrained")
    ax=axes[0]
    for frame,label,color in [(pilot[pilot.dataset.eq("hiddenbench")],"Pilot (4 backbones)","#6379a4"),
                               (main[main.dataset.eq("hiddenbench")],"Main partial (2 backbones)","#ba603d")]:
        ax.plot(frame["round"],100*frame.wrong_consensus,marker="o",label=label+" wrong unanimous",color=color)
        ax.plot(frame["round"],100*frame.accuracy,marker="s",linestyle="--",label=label+" accuracy",color=color)
    ax.set(xlabel="Debate round",ylabel="Percent",title="A. Agreement without accuracy",xticks=[0,4,8,16],ylim=(0,100))
    ax.legend(fontsize=7,loc="upper left")
    ax=axes[1]
    labels=["Replay when absent","Replay when preincluded","Access × replay"]
    subset=contrasts[contrasts.dataset.eq("hiddenbench")].set_index("contrast").loc[["replay_absent_R16","replay_preincluded_R16","same_claim_access_x_replay_R16"]]
    for i,(_,row) in enumerate(subset.iterrows()):
        ax.errorbar(100*row.effect,i,xerr=[[100*(row.effect-row.ci_low)],[100*(row.ci_high-row.effect)]],
                    color="#317b79",fmt="o",capsize=4)
    ax.axvline(0,color="gray",lw=1)
    ax.set(yticks=range(3),yticklabels=labels,xlabel="Paired effect (percentage points)",title="B. R16 replay, 42 items")
    ax.invert_yaxis()
    ax=axes[2]
    actions=["continue","adaptive","structured_exchange","independent"]
    selected=route[route["round"].eq(16)&route.dataset.eq("hiddenbench")].pivot(index="action",columns="model",values="accuracy").loc[actions]
    x=np.arange(len(actions))
    for i,(model,color,label) in enumerate([("qwen35_9b","#6379a4","Qwen"),("gemma4_12b","#ba603d","Gemma")]):
        ax.bar(x+(i-.5)*.34,100*selected[model],width=.34,label=label,color=color)
    ax.set(xticks=x,xticklabels=["Continue","Adaptive","Structured\nexchange","Independent"],ylabel="Accuracy (%)",
           title="C. R16, matched 9-call branches",ylim=(0,100))
    ax.legend()
    fig.suptitle("Frozen 2026-12-07 | Descriptive partial Main evidence; not final confirmatory inference",fontsize=12)
    for suffix in ("png","pdf"):
        fig.savefig(root/f"consolidated_findings.{suffix}",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot",type=Path,required=True)
    plot(parser.parse_args().snapshot)
