"""Fig. Q1 (v18): reached-by-t vs successful-at-t on the LIBERO-Plus TEST set (fresh 350 x 3 per policy, no termination),
from figures/data/q1_test.json (compute_q1_test.py). Gap shaded vermilion; dotted line at the 520-step limit."""
import json, numpy as np
from style3 import *
setup(7.0)
d = json.load(open("/mnt/nas/ishneet/qplan/paper/latex/figures/data/q1_test.json"))
fig, axs = plt.subplots(1, 2, figsize=(COL, 1.55), sharey=False)
fig.subplots_adjust(left=0.1, right=0.98, bottom=0.2, top=0.86, wspace=0.28)
for ax, (pol, name, yl) in zip(axs, (("fastwam", "Fast-WAM", (0, 70)), ("pi05", "π$_{\\mathbf{0.5}}$", (0, 95)))):
    t = np.arange(1, 701); by = np.array(d[pol]["by"]); at = np.array(d[pol]["at"])
    ax.fill_between(t, at, by, color=ACCENT_L, lw=0)
    ax.plot(t, by, color=G3, lw=1.3); ax.plot(t, at, color=BRAND, lw=1.4)
    ax.axvline(520, color=INK2, lw=0.6, ls=(0, (1, 2)))
    g = by[519] - at[519]
    ax.text(400, at[519] + (by[519] - at[519]) * 0.5, "undone", ha="center", va="center", fontsize=6.0, color=ACCENT, fontweight="bold")
    ax.set_title(name, fontsize=7.2, fontweight="bold", color=INK, pad=2)
    ax.set_xlim(0, 700); ax.set_ylim(*yl); ax.set_xticks([0, 260, 520, 700]); ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel("step $t$", labelpad=1, fontsize=6.6)
axs[0].set_ylabel("test attempts (%)", labelpad=1, fontsize=6.6)
axs[0].text(30, 61, "reached by $t$", color=G4, fontsize=6.3); axs[0].text(300, 30, "holds at $t$", color=BRAND, fontsize=6.3, fontweight="bold")
save(fig, "fig_q1")
