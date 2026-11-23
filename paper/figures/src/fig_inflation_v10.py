"""Supp. fig v10 (BiCAT bar style): within-task AUROC (target: ever successful) on 1,041 FastWAM validation rollouts
(heads: both policies), scored on recordings cut at first success vs full rollouts. Values as in v9 (VERIFIER_RESULTS):
Robometer 0.920/0.753; terminated-label head 0.977/0.745 (FastWAM), 0.972/0.783 (pi0.5); StayDone head 0.951/0.942,
0.872/0.878; length only 0.997/0.5; TOPReward-32B full only 0.906."""
import numpy as np
from style3 import *
setup(7.0)
R = [("Video length only", 0.997, 0.500, G3), ("Robometer-4B", 0.920, 0.753, G3), ("TOPReward-32B", None, 0.906, G3),
     ("Cut-label verifier, Fast-WAM", 0.977, 0.745, G3), ("Cut-label verifier, π$_{0.5}$", 0.972, 0.783, G3),
     ("StayDone, Fast-WAM", 0.951, 0.942, BRAND), ("StayDone, π$_{0.5}$", 0.872, 0.878, BRAND)]
fig = plt.figure(figsize=(COL, 2.25)); ax = fig.add_axes([0.37, 0.12, 0.6, 0.78])
y = np.arange(len(R))[::-1] * 1.0; h = 0.36
for yi, (name, cut, full, c) in zip(y, R):
    if cut is not None:
        ax.barh(yi + h / 2, cut - 0.5, left=0.5, height=h, color=G2 if c == G3 else BRAND_L)
        ax.text(cut + 0.004, yi + h / 2, f"{cut:.2f}", va="center", ha="left", fontsize=5.6, color=G4)
    ax.barh(yi - h / 2, full - 0.5, left=0.5, height=h, color=G4 if c == G3 else BRAND)
    ax.text(full + 0.004, yi - h / 2, f"{full:.2f}", va="center", ha="left", fontsize=5.8, color=INK, fontweight="bold")
    ax.text(0.49, yi, name, va="center", ha="right", fontsize=6.4, color=BRAND if c == BRAND else INK,
            fontweight="bold" if c == BRAND else "normal")
ax.set_xlim(0.5, 1.04); ax.set_ylim(-0.6, y[0] + 0.6); ax.set_yticks([]); ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.spines["left"].set_visible(False); ax.grid(True, axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.set_xlabel("within-task AUROC", labelpad=1, fontsize=6.6)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=G2, label="recording cut at first success"), Patch(color=G4, label="full rollout")],
          loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=2, fontsize=6.0, handlelength=1.2, columnspacing=0.8)
save(fig, "fig3_inflation")
