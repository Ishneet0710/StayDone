"""Plot the logged controls for the selected hold-only successes. No new simulation."""

from itertools import groupby

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from roboeval_loss_horizons import ROOT, SOURCES, STEPS_PER_SECOND, read_jsonl, rows


def main():
    data = list(rows(ROOT))
    logs = {s["tag"]: s for task in SOURCES for s in read_jsonl(ROOT / "guard" / f"{task}.jsonl")}
    names = {"CubeHandover": "Cube handover", "StackTwoBlocks": "Block stacking",
             "PickSingleBookFromTable": "Book pickup", "LiftPot": "Pot lifting", "RotateValve": "Valve turning"}
    chosen = [r for r in data if r["first_end"] and not r["deadline_end"]]
    intact = sum(not r["lost_within_1s"] for r in chosen)
    ink, slate, green, orange = "#132E40", "#41576B", "#12776E", "#DB7043"
    fig = plt.figure(figsize=(11, 8.4), facecolor="white")
    ax = fig.add_axes([.195, .135, .66, .66])
    fig.text(.045, .938, "When did continued motion lose the goal?", fontsize=20, color=ink, weight="bold")
    fig.text(.045, .881, f"On {len(chosen)} starts, holding at first success worked and running to the deadline failed. "
             f"On {intact} of them,\nthe goal stayed true for at least one more second of action.",
             fontsize=11.4, linespacing=1.4, color=slate)
    fig.legend(handles=[Patch(color=green, label="Goal true"), Patch(color=orange, label="Goal false"),
                        plt.Line2D([], [], color=ink, linestyle="--", label="One second"),
                        plt.Line2D([], [], color=ink, marker="x", linestyle="", label="Forced failure")],
               loc="upper left", bbox_to_anchor=(.183, .859), ncol=4, fontsize=9, frameon=False)
    ax.text(1.10, 1.012, "Simple rule\nsuccesses", ha="center", va="bottom",
            fontsize=9, color=slate, transform=ax.transAxes)
    y = 0
    for task, group in groupby(chosen, key=lambda r: r["task"]):
        group = list(group)
        traces = [(logs[r["tag"]]["predicates"][r["first_step"]:], r["forced_deadline"]) for r in group]
        center = y + (len(group) - 1) / 2
        ax.text(-.028, center, names[task], transform=ax.get_yaxis_transform(), color=ink,
                ha="right", va="center", fontsize=10, weight="bold")
        ax.text(1.10, center, f'{sum(r["loo_end"] for r in group)} / {len(group)}',
                transform=ax.get_yaxis_transform(), color=ink, fontsize=11, va="center", ha="center")
        for trace, forced in sorted(traces, key=lambda v: v[0].index("0")):
            start = 0
            for bit, run in groupby(trace):
                n = len(list(run))
                ax.broken_barh([(start / STEPS_PER_SECOND, n / STEPS_PER_SECOND)], (y-.39, .78),
                               facecolors=green if bit == "1" else orange, linewidth=0)
                start += n
            if forced:
                ax.plot(start / STEPS_PER_SECOND, y, marker="x", color=ink, ms=6, mew=1.5)
            y += 1
        y += .8
    ax.axvline(1, color=ink, ls="--", lw=1.35)
    ax.set(ylim=(y-1.3, -.65), xlim=(0, 18), yticks=[], xticks=[0, 1, *range(2, 19, 2)])
    ax.set_xlabel("Seconds of recorded policy execution after first success", color=slate, labelpad=6)
    ax.tick_params(axis="x", colors=slate, labelsize=9, length=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.045, .031, "RoboEval   /   128 training starts, 125 reached the goal. Each row shows one selected trajectory up to the deadline or failure.\n"
             "Both stop strategies were scored after five seconds of holding. The simple rule uses a timer or guarded release chosen on the other 15 starts per task.",
             fontsize=8.6, linespacing=1.5, color=slate)
    fig.savefig(ROOT / "loss_horizons.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
