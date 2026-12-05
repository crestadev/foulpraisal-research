"""Plot registered recognition endpoints and measured service-time quantiles."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(summary, path):
    arms=["one","five","full","prefix5","early5"]
    labels=["One midpoint","Five uniform","Full tracklet","First five","Early stop"]
    ys=[4.6,3.6,2.6,1.0,0.]
    fig,(perf,cost)=plt.subplots(1,2,figsize=(10,4.5),width_ratios=[1.15,1],
                                 sharey=True,layout="constrained")
    styles=[("accuracy","Accuracy","#126d79","o",.14),("coverage","Coverage","#414b57","s",0),
            ("unreadable_recall","Unreadable recall","#a44e2a","^",-.14)]
    for key,label,color,marker,offset in styles:
        perf.scatter([100*summary["performance"][a]["mean"][key] for a in arms],
                     [y+offset for y in ys],s=39,color=color,marker=marker,label=label,zorder=3)
    perf.set(yticks=ys,yticklabels=labels,xlim=(-2,102),xlabel="Match-weighted percentage",
             title="Decisions on 128 tracklets")
    perf.legend(loc="lower left",bbox_to_anchor=(0,-.39),ncol=3,fontsize=8,frameon=False)
    for y,arm in zip(ys,arms):
        timing=summary["timing"][arm]["wall_s"]
        median,p95=1000*timing["median"],1000*timing["p95"]
        cost.plot([median,p95],[y,y],color="#687c89",linewidth=2)
        cost.scatter(median,y,c="#126d79",s=42,zorder=3)
        cost.scatter(p95,y,facecolors="white",edgecolors="#687c89",s=36,zorder=3)
    cost.set(xscale="log",xlabel="Crop-to-decision time (ms, log scale)",title="CPU timing on 24 paired tracklets")
    cost.scatter([],[],color="#126d79",label="Median")
    cost.scatter([],[],facecolors="white",edgecolors="#687c89",label="95th percentile")
    cost.legend(loc="lower left",bbox_to_anchor=(0,-.39),ncol=2,fontsize=8,frameon=False)
    for ax in (perf,cost):
        ax.grid(axis="x",alpha=.22)
        ax.axhline(1.8,color=".82",linewidth=.8)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.set_ylim(-.7,5.2)
    fig.suptitle("Jersey recognition on two held-out matches",fontsize=15,fontweight="bold")
    with path.open("xb") as stream:
        fig.savefig(stream,format="png",dpi=165,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    plot(json.loads(args.summary.read_text()),args.output)
