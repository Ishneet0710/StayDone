"""Fig. 4 v2 (LIT Fig.1-centre style): persistent success vs policy steps per instance, test set (350 x 3, order-averaged,
after the 100-step hold). Arrow per policy: timer + Robometer (hollow grey) -> StayDone stop + accept (filled blue).
Values: after_hold_grid.txt and top_rows.txt — Fast-WAM timer + TOPReward 52.43/863 -> 57.714/805.45; pi0.5 timer + Robometer 78.333/710.1 -> 82.000/501.0."""
from matplotlib.patches import FancyArrowPatch
from style3 import *
setup(7.0)
P = [("Fast-WAM", "o", (863.0, 52.43), (805.45, 57.714), (858, 66.5)), ("π$_{\\mathbf{0.5}}$", "s", (710.10, 78.333), (501.0, 82.000), (640, 75.8))]
fig = plt.figure(figsize=(COL, 2.05)); ax = fig.add_axes([0.13, 0.18, 0.84, 0.78])
for name, m, cr, sd, bx in P:
    ax.add_patch(FancyArrowPatch(cr, sd, arrowstyle="-|>", mutation_scale=11, lw=1.6, color=ACCENT if False else BRAND, shrinkA=7, shrinkB=8, zorder=4))
    ax.scatter(*cr, marker=m, s=52, facecolor="white", edgecolor=G3, lw=1.4, zorder=5)
    ax.scatter(*sd, marker=m, s=70, color=BRAND, edgecolor="white", lw=0.8, zorder=6)
    dpt = sd[1] - cr[1]; dst = sd[0] - cr[0]
    ax.text(bx[0], bx[1], f"Δ +{dpt:.1f} pts\nΔ −{abs(dst):.0f} steps", fontsize=5.8, color=INK2, ha="left", va="top", linespacing=1.25,
            bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.2", fc="white", ec=G2, lw=0.6))
    ax.text(sd[0], sd[1] + 2.6, name, fontsize=7.0, color=INK, fontweight="bold", ha="center", va="bottom")
ax.scatter([], [], marker="o", s=34, facecolor="white", edgecolor=G3, lw=1.3, label="timer + stronger zero-shot judge")
ax.scatter([], [], marker="o", s=40, color=BRAND, label="StayDone")
leg = ax.legend(loc="lower left", title="Controller", title_fontsize=6.3, fontsize=6.2, handletextpad=0.3, borderaxespad=0.3,
                frameon=True, edgecolor=G2, framealpha=1.0)
leg.get_frame().set_linewidth(0.6); leg._legend_box.align = "left"
ax.set_xlim(420, 960); ax.set_ylim(44, 92); ax.set_xticks([500, 600, 700, 800, 900]); ax.set_yticks([50, 60, 70, 80, 90])
ax.set_xlabel("policy steps per instance (excl. holds and resets)", labelpad=1, fontsize=6.6)
ax.set_ylabel("persistent success (%)", labelpad=1, fontsize=6.6)
ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
save(fig, "fig3_arrows")
