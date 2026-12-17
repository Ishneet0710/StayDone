"""Show the time relationship of opening commands and first success in the frozen protocol."""

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from roboeval_release import ROOT, protocol
from roboeval_release_report import validate


def plot():
    cfg = protocol()
    ink, muted = "#153048", "#4b6477"
    blue, gray, green, red = "#3868a0", "#e4ecf2", "#0a8266", "#d64927"
    names = {"CubeHandover": "Cube handover", "StackTwoBlocks": "Block stacking",
             "StackSingleBookShelf": "Book shelving", "PackBox": "Box packing", "LiftTray": "Tray lifting"}
    fig, axes = plt.subplots(5, 1, figsize=(11.4, 7.8), sharex=True)
    fig.subplots_adjust(left=.225, right=.81, top=.766, bottom=.155, hspace=.55)
    fig.text(.04, .93, "When does opening a gripper signal completion?", fontsize=19, color=ink, weight="bold")
    fig.text(.04, .88, "First scene per task. Both command tracks come from the original rollout, including what happened after the proposed stop.",
             color=muted, fontsize=10.4)
    fig.legend(handles=[Patch(color=blue, label="Close command"), Patch(color=gray, label="Open command"),
                        Line2D([], [], color=red, lw=2, label="Proposed stop"),
                        Line2D([], [], color=green, lw=2, ls="--", label="First simulator success")],
               loc="upper left", bbox_to_anchor=(.033,.862), frameon=False, ncol=4, labelcolor=ink)
    fig.text(.837, .779, "Stop", fontsize=10, weight="bold", color=red)
    fig.text(.907, .779, "First", fontsize=10, weight="bold", color=green)
    for i, (ax, family) in enumerate(zip(axes, names, strict=True)):
        row = validate(ROOT, family, cfg)[0]
        y = (ax.get_position().y0 + ax.get_position().y1) / 2
        fig.text(.042, y+.005, names[family], fontsize=11, weight="bold", color=ink)
        fig.text(.042, y-.019, "Fresh" if i < 2 else "Archived", fontsize=9, color=muted)
        for j, (t, pair) in enumerate(row["changes"]):
            end = row["changes"][j+1][0] if j+1 < len(row["changes"]) else row["count"] + 1
            for hand, closed in enumerate(pair):
                ax.barh(1-hand, end-t, left=t, height=.82, color=blue if closed else gray, lw=0)
        stop, first = row["stops"]["history"], row["first_success"]
        ax.axvline(stop, color=red, lw=2)
        if first:
            ax.axvline(first, color=green, lw=2, ls="--")
        fig.text(.839, y, str(stop), va="center", fontsize=11, color=red, weight="bold")
        fig.text(.909, y, str(first or "–"), va="center", fontsize=11, color=green, weight="bold")
        ax.set(yticks=[1,0], yticklabels=["A","B"], ylim=(-.56, 1.56), xlim=(0,205), xticks=np.arange(0,201,25))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=muted, labelsize=9)
    axes[-1].set_xlabel("Simulator step  ·  20 per second", fontsize=10, color=ink)
    fig.text(.04, .047, "The history rule waits five steps after accepting an opening. Tray lifting had no qualifying opening and used the deadline.",
             color=muted, fontsize=10.2)
    fig.savefig(ROOT / "command_timing.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot()
