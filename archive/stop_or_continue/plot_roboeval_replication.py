"""Plot performance, disagreement and action cost from the verified archive."""

import json

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from roboeval_replication import ROOT


def plot(root):
    report = json.loads((root / "metrics.json").read_text())
    metrics = report["metrics"]
    pooled = metrics["pooled"]
    labels = {"timer": "Task timer", "shared": "90-step timer", "release": "Gripper release",
              "policy": "Policy completion score", "now": "Robometer · now", "one": "Robometer · +1",
              "two": "Robometer · +2", "three": "Robometer · +3", "late_two": "Later trigger · +2",
              "deadline": "Full deadline"}
    labels = {k: label for k, label in labels.items() if k in pooled}
    ink, gray, blue, teal = "#142e42", "#476378", "#265da1", "#007365"
    fig, ax = plt.subplots(figsize=(11.6, 7.2))
    fig.subplots_adjust(left=.035, bottom=.04, top=.97, right=.97)
    ax.set(xlim=(0, 100), ylim=(len(labels) + 3.4, -2.1))
    ax.set_axis_off()
    ax.text(.4, -1.42, "Which stopping rule kept the goal?", fontsize=19, weight="bold", color=ink)
    ax.text(.4, -.72, "32 fresh RoboEval starts   /   One attempt each   /   Success after a five-second hold",
            fontsize=11, color=gray)
    for x, label in ((.4, "Rule"), (28, "Successes"), (54, "Cube"), (64, "Stack"), (78, "Wins / losses"), (94.5, "Steps")):
        ax.text(x, .25, label, ha="left" if x <= 28 else "center", color=gray, fontsize=10, weight="bold")
    for i, (key, name) in enumerate(labels.items()):
        y = i + 1
        color = {"timer": blue, "two": teal}.get(key, gray)
        weight = "bold" if key in ("timer", "two") else "normal"
        if i % 2 == 0:
            ax.add_patch(Rectangle((0, y - .47), 100, .94, color="#f2f6f9", lw=0))
        def label(x, text, align="center"):
            ax.text(x, y, text, ha=align, va="center", color=color, weight=weight, fontsize=10.5)
        label(.4, name, "left")
        score = pooled[key]["success"]
        for n, c in ((report["n"], "#e0e8ef"), (score, color)):
            ax.add_patch(Rectangle((28, y - .16), 15 * n / report["n"], .32, color=c, lw=0))
        label(46.5, f"{score}/32")
        for x, family in ((54, "CubeHandover"), (64, "StackTwoBlocks")):
            label(x, str(metrics[family][key]["success"]) + "/16")
        comparison = report["alternative_vs_timer"].get(key)
        label(78, str(comparison["wins"]) + " / " + str(comparison["losses"]) if comparison else "reference")
        label(94.5, f'{pooled[key]["steps"]:.1f}')
    ax.text(.4, len(labels) + 1.06, "Wins and losses compare each rule with the task timer on the same scenes. Steps exclude the hold and inference.",
            fontsize=10, color=gray)
    ax.text(.4, len(labels) + 1.7, "The task timer stops at 101 steps on CubeHandover and 90 on StackTwoBlocks. +2 means two more policy chunks.",
            fontsize=10, color=gray)
    ax.text(.4, len(labels) + 2.48, "The primary comparison was fixed before collection. Other rows are descriptive.",
            fontsize=10.5, color=ink, weight="bold")
    fig.savefig(root / "comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot(ROOT)
