"""Show paired development outcomes from the two audit CSVs."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from roboeval_audit import DEFAULT, FAMILIES, HORIZONS, SEEDS


def load(folder):
    with (folder / "scenes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if [(r["task"], int(r["seed"])) for r in rows] != [(f, s) for f in FAMILIES for s in SEEDS]:
        raise ValueError("The plot requires all 16 matched development starts")
    return rows


def panel(ax, rows, label):
    ink, teal, gray = "#17344a", "#08786c", "#e7edf1"
    ax.set(xlim=(-2.35, 6.35), ylim=(9.4, -1.9))
    ax.set_axis_off()
    ax.text(-2.25, -1.47, label, fontsize=12, weight="bold", color=ink)
    ax.text(-2.25, -.42, "Seed", color=ink, fontsize=9)
    ax.text(-.65, -.42, "Step", ha="center", color=ink, fontsize=9)
    for i, row in enumerate(rows):
        ax.text(-2.25, i + .48, row["seed"], va="center", fontsize=9, color=ink)
        ax.text(-.65, i + .48, row["t"], ha="center", va="center", fontsize=9, color=ink)
    ax.text(-2.25, 8.6, "Successes", color=ink, fontsize=10, weight="bold")
    for j, (key, title) in enumerate(zip((*HORIZONS, "deadline", "historical"),
                                         ("Now", "+1", "+2", "+3", "Limit", "90"))):
        if key == "historical":
            j += .25
        ax.text(j + .5, -.42, title, ha="center", fontsize=9, color=ink)
        for i, row in enumerate(rows):
            success = int(row[key])
            ax.add_patch(Rectangle((j + .04, i + .05), .92, .86, color=teal if success else gray, lw=0))
            if success:
                ax.text(j + .5, i + .46, "✓", ha="center", va="center", fontsize=11, color="white")
        count = sum(int(r[key]) for r in rows)
        ax.text(j + .5, 8.6, f"{count}/8", ha="center", color=ink, weight="bold", fontsize=10)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4))
    fig.subplots_adjust(left=.04, right=.97, bottom=.095, top=.83, hspace=.12, wspace=.11)
    fig.text(.045, .938, "When did the goal survive the five-second hold?",
             fontsize=19, color="#17344a", weight="bold")
    fig.text(.045, .895, "Each row compares the same scene. Teal marks success. Step gives the decision time in simulator steps.",
             fontsize=10.5, color="#465e72")
    for col, (folder, title) in enumerate(((DEFAULT, "40% timing floor"), (DEFAULT / "early", "No timing floor  ·  exploratory"))):
        data = load(folder)
        fig.text(.045 + col * .49, .845, title, color="#08786c", fontsize=13, weight="bold")
        for i, family in enumerate(FAMILIES):
            panel(axes[i, col], [r for r in data if r["task"] == family], family)
    fig.text(.045, .056, "Now to +3 gives the number of extra chunks. Limit uses the 400-step deadline. The last column uses the original 90-step timer.",
             fontsize=10, color="#465e72")
    fig.text(.045, .028, "RoboEval development  /  Frozen Robometer threshold  /  16 scenes reused in both columns",
             fontsize=9, color="#465e72")
    fig.savefig(DEFAULT / "choices.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
