"""Plot verified paired outcomes, ordered by scene seed within task."""

import json

from matplotlib import pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch

from roboeval_release import ROOT
from roboeval_timing import read_jsonl


def plot():
    names = {"CubeHandover": "Cube handover", "StackTwoBlocks": "Block stacking",
             "PickSingleBookFromTable": "Book pickup", "LiftTray": "Tray lifting",
             "LiftPot": "Pot lifting", "StackSingleBookShelf": "Book shelving",
             "PackBox": "Box packing", "RotateValve": "Valve turning"}
    inks = ("#142f48", "#4d6478")
    colors = {"both": "#d4e3ed", "now_only": "#047b62", "later_only": "#bb5409",
              "neither": "#6c526f", "unreached": "#ffffff"}
    metrics = json.loads((ROOT / "opportunity.json").read_text())["first"]
    pooled = metrics["pooled"]
    labels = {"both": "Both", "now_only": "Hold only", "later_only": "Continue only",
              "neither": "Neither", "unreached": "Never reached"}
    counts = {**pooled["common_end"], "unreached":pooled["n"]-pooled["reached"]}
    fig = plt.figure(figsize=(11.5,6.4))
    ax = fig.add_axes([.04,.15,.92,.595])
    ax.set(xlim=(-5.5,22.25), ylim=(-.65,8.65))
    ax.axis("off")
    fig.text(.04,.916,"When did one more second of action help?",size=20,weight="bold",color=inks[0])
    fig.text(.04,.855,"Both branches start at first success. The score is taken six seconds later, after each branch has held for at least five seconds.",
             size=10.1,color=inks[1])
    fig.legend(handles=[Patch(facecolor=c,edgecolor=c if k!="unreached" else "#9aabb9",
                              label=f"{labels[k]}   {counts[k]}") for k,c in colors.items()],
               loc="upper left",bbox_to_anchor=(.032,.82),ncol=5,frameon=False,labelcolor=inks[0],
               fontsize=10.5,handlelength=1.05,columnspacing=2.35)
    ax.text(-5.5,8.13,"RoboEval task",color=inks[1],size=10,weight="bold",va="center")
    ax.text(.12,8.13,"One square per start, in seed order",color=inks[1],size=10,va="center")
    for x,key in [(17.45,"now_only"),(20.55,"later_only")]:
        ax.text(x,8.13,labels[key],color=colors[key],size=10,weight="bold",ha="center",va="center")
    for i,(family,label) in enumerate(names.items()):
        y = 7-i
        ax.text(-5.5,y,label,va="center",color=inks[0],size=11)
        rows = sorted(sum((read_jsonl(ROOT/"first_pairs"/f"{family}-{j}.jsonl") for j in (0,1)), []),
                      key=lambda r:r["tag"])
        for x,row in enumerate(rows):
            key = row["reason"]
            if key is None:
                a,b = (row[k]["common_end"] for k in ("now","later"))
                key = ("both" if b else "now_only") if a else ("later_only" if b else "neither")
            ax.add_patch(FancyBboxPatch((x+.12,y-.33),.77,.66,boxstyle="round,pad=0,rounding_size=.085",
                         facecolor=colors[key], edgecolor=colors[key] if key!="unreached" else "#9aabb9"))
        for x,key in [(17.45,"now_only"),(20.55,"later_only")]:
            n=metrics[family]["common_end"][key]
            ax.text(x,y,str(n),color=colors[key] if n else "#657b8b",size=11,
                    weight="bold" if n else "normal",ha="center",va="center")
    fig.text(.04,.074,"Only cube handover had scenes favoring both choices. Each task has 16 training starts with one attempt per start.",
             size=10.4,color=inks[0],weight="bold")
    fig.text(.04,.034,"Three starts never reached the goal. The first-success trigger uses simulator information unavailable to a deployed robot.",
             size=9.9,color=inks[1])
    fig.savefig(ROOT/"first_pairs.png",dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot()
