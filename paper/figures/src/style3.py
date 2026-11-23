"""v3 figure style (v7 palette: StayDone blue #1F4E9E, undone vermilion #E4572E, baseline grey #8A8F98, graphite text) (MAGIC-lab look): Roboto (sans), one brand colour for StayDone, one accent for 'undone / flag',
greys for baselines. Print, light mode. Palette checked with the dataviz validator (brand vs accent vs grey)."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BRAND = "#1F4E9E"    # StayDone
NAVY = "#1F4E9E"     # StayDone bars (BiCAT-style dark)
BRAND_L = "#9fb5dc"  # light brand
BRAND_XL = "#e4ebf6"
ACCENT = "#E4572E"   # undone / flag / continue
ACCENT_L = "#f6c4b5"
KEPT = "#1F4E9E"     # hold / kept (frames only)
INK = "#263238"; INK2 = "#55555a"; MUTED = "#8a8a8f"
G1 = "#ececea"; G2 = "#d2d2ce"; G3 = "#8A8F98"; G4 = "#6b7079"
GRID = "#e6e6e3"; AXIS = "#bdbdb8"
COL = 3.45; FULL = 7.16

def setup(base=7.5):
    mpl.rcParams.update({
        "font.family": ["Roboto", "DejaVu Sans"], "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
        "xtick.labelsize": base - 0.5, "ytick.labelsize": base - 0.5, "legend.fontsize": base - 0.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.pad_inches": 0.01, "figure.dpi": 200,
        "mathtext.fontset": "custom", "mathtext.rm": "Roboto", "mathtext.it": "Roboto:italic", "mathtext.bf": "Roboto:bold",
    })

def rbox(ax, x, y, w, h, fc, ec="none", lw=0.8, r=0.08, z=1, **kw):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, **kw)
    ax.add_patch(p); return p

def chip(ax, x, y, txt, fc="white", tc=INK, fs=6.5, **kw):
    return ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold", zorder=6,
                   bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.35", fc=fc, ec="none"), **kw)

def save(fig, name):
    d = "/mnt/nas/ishneet/qplan/paper/latex/figures/"
    fig.savefig(d + name + ".pdf", dpi=600); fig.savefig(d + name + ".png", dpi=220)
