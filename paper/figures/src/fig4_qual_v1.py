"""Fig. 4 (v17): Force2Act Fig.5-style qualitative grid from figures/assets/filmstrip/manifest.json (fresh test set, real replays).
Rows: 4 instances. Cols 1-3: StayDone attempt (approach / goal reached / StayDone stop). Cols 4-6: state after the 100-step hold
for StayDone, one attempt to the 520 cap, per-task timer + Robometer. Strip under cols 1-3: logged success predicate of the
StayDone attempt if the policy continued (to 700): grey = not yet reached, blue = goal holds, vermilion = undone; navy tick = stop.
Zoom circles on the key object (manifest pixel); moka-pot outcome zooms placed by hand on the stove (pot out of frame)."""
import json, numpy as np
from PIL import Image
from matplotlib.patches import Circle, Rectangle, ConnectionPatch
from style3 import *
setup(6.8)
D = "/mnt/nas/ishneet/qplan/paper/latex/figures/assets/filmstrip/"
M = json.load(open(D + "manifest.json"))
GREEN_OK = BRAND; BAD = ACCENT; NOTYET = "#d9dce1"
ROWS = [  # instance, label, crop (x0,y0), zoom per column: (src_x, src_y) in full-res px, inset centre as crop fraction
    ("pi05_fresh_task746", ("Moka pot", "$\\pi_{0.5}$"), (0, 100), (0.80, 0.62)),
    ("fastwam_fresh_task2005", ("Microwave", "Fast-WAM"), (0, 220), (0.80, 0.70)),
    ("pi05_fresh_task535", ("Mug + pudding", "$\\pi_{0.5}$"), (50, 440), (0.84, 0.30)),
    ("pi05_fresh_task492", ("Book in caddy", "$\\pi_{0.5}$"), (104, 130), (0.18, 0.70)),
]
CW, CH = 920, 511
HAND = {"pi05_fresh_task746": {"fixedcap_hold_end": (120, 470), "clock_robometer_hold_end": (120, 470)},
        "fastwam_fresh_task2005": {k: (185, 430) for k in ["staydone_stop", "staydone_hold_end", "fixedcap_hold_end", "clock_robometer_hold_end"]},
        }
RZ = {"fastwam_fresh_task2005": 95, "pi05_fresh_task492": 120}
GAMMA = {"pi05_fresh_task492": 0.4, "fastwam_fresh_task2005": 0.6}
COLS = [("approach", "Approach"), ("success_reached", "Goal reached"), ("staydone_stop", "StayDone stop"),
        ("staydone_hold_end", "StayDone"), ("fixedcap_hold_end", "One attempt"), ("clock_robometer_hold_end", "Timer + Robometer")]
KEYPIX = {"approach": "staydone_approach", "success_reached": "staydone_success_reached", "staydone_stop": "staydone_staydone_stop",
          "staydone_hold_end": "staydone_staydone_hold_end", "fixedcap_hold_end": "fixedcap_hold_end", "clock_robometer_hold_end": "clock_robometer_hold_end"}
W = FULL; L = 0.36; gap = 0.035; sep = 0.10
fw = (W - L - 0.02 - 5 * gap - 2 * sep) / 6; fh = fw * CH / CW
strip_h = 0.075; below = 0.25; head = 0.36; legend = 0.17
pitch = fh + below
H = head + 4 * pitch + legend
fig = plt.figure(figsize=(W, H))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")
def xcol(c): return L + c * (fw + gap) + (sep if c >= 3 else 0) + (sep if c >= 4 else 0) * 0 + (sep if c >= 4 else 0) * 0
xs = [L + c * (fw + gap) + (sep if c >= 3 else 0) for c in range(6)]
xs[4] += 0.05; xs[5] += 0.10
fw2 = fw - 0.05 * 0
def icon(x, y, ok):
    bg.add_patch(Circle((x, y), 0.055, color=GREEN_OK if ok else BAD, zorder=5))
    bg.text(x, y - 0.003, "✓" if ok else "✗", fontsize=6.5, color="white", ha="center", va="center", fontweight="bold", family="DejaVu Sans", zorder=6)
for c, (k, t) in enumerate(COLS):
    yh = H - head + 0.03
    if c >= 3:
        bg.add_patch(FancyBboxPatch((xs[c], yh), fw, 0.15, boxstyle="round,pad=0,rounding_size=0.03", fc=G1, ec="none"))
        bg.text(xs[c] + fw / 2 - 0.07, yh + 0.075, t, ha="center", va="center", fontsize=6.8, fontweight="bold", color=BRAND if c == 3 else INK)
        icon(xs[c] + fw / 2 + 0.07 + len(t) * 0.022, yh + 0.075, c == 3)
    else:
        bg.text(xs[c] + fw / 2, yh + 0.075, t, ha="center", va="center", fontsize=6.8, fontweight="bold", color=INK)
bg.text((xs[0] + xs[2] + fw) / 2, H - 0.07, "StayDone attempt", ha="center", va="center", fontsize=6.6, color=INK2, style="italic")
bg.plot([xs[0], xs[2] + fw], [H - 0.13, H - 0.13], color=G2, lw=0.7)
bg.text((xs[3] + xs[5] + fw) / 2, H - 0.07, "attempt returned by each controller, after the 100-step hold", ha="center", va="center", fontsize=6.6, color=INK2, style="italic")
bg.plot([xs[3], xs[5] + fw], [H - 0.13, H - 0.13], color=G2, lw=0.7)
for c in (3, 4, 5):
    xl = xs[c] - (sep if c == 3 else gap + 0.05) / 2
    bg.plot([xl, xl], [legend + 0.02, H - head + 0.17], color=INK2 if c == 3 else G3, lw=0.9 if c == 3 else 0.7, ls=(0, (3, 2)))
for r, (inst, lab, (x0, y0), zc) in enumerate(ROWS):
    I = next(i for i in M["instances"] if i["instance"] == inst)
    ytop = H - head - r * pitch; yb = ytop - fh
    bg.text(L - 0.20, yb + fh / 2, lab[0], rotation=90, ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK)
    bg.text(L - 0.08, yb + fh / 2, lab[1], rotation=90, ha="center", va="center", fontsize=6.4, color=INK2)
    for c, (k, t) in enumerate(COLS):
        im = np.asarray(Image.open(D + I["frames"][k]).convert("RGB"))
        crop = im[y0:y0 + CH, x0:x0 + CW]
        ax = fig.add_axes([xs[c] / W, yb / H, fw / W, fh / H]); ax.imshow(crop, interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        if c >= 3 or c == 2:
            src = HAND.get(inst, {}).get(k) or I["key_object"]["pixel_xy_saved_agentview"].get(KEYPIX[k])
            sx, sy = src[0] - x0, src[1] - y0
            R = RZ.get(inst, 70); z = im[max(0, int(src[1]) - R):int(src[1]) + R, max(0, int(src[0]) - R):int(src[0]) + R]
            g = GAMMA.get(inst)
            if g: z = ((z.astype(float) / 255) ** g * 255).astype(np.uint8)
            cx, cy = zc[0] * CW, zc[1] * CH; rr = 0.36 * CH
            ax.plot([sx, cx], [sy, cy], color="white", lw=0.8, zorder=3)
            ax.add_patch(Circle((sx, sy), R * 0.55, fill=False, ec="white", lw=0.9, zorder=3))
            ax.imshow(z, extent=(cx - rr, cx + rr, cy + rr, cy - rr), zorder=4, interpolation="lanczos",
                      clip_path=Circle((cx, cy), rr, transform=ax.transData))
            ax.add_patch(Circle((cx, cy), rr, fill=False, ec="white", lw=1.4, zorder=5))
            ax.set_xlim(0, CW); ax.set_ylim(CH, 0)
    # strip under cols 0-2
    tr = np.array(I["staydone_trace"]["success_logged_steps_1_to_700"], bool); fs = I["staydone_trace"]["first_success_step"]
    stop = I["staydone_trace"]["stop_step"]; T = 700
    sx0 = xs[0]; sw = xs[2] + fw - xs[0]; sy = yb - 0.035 - strip_h
    seen = False
    for i in range(T):
        if tr[i]: seen = True
        col = BRAND if tr[i] else (BAD if seen else NOTYET)
        bg.add_patch(Rectangle((sx0 + sw * i / T, sy), sw / T * 1.02, strip_h, color=col, lw=0))
    ts = I["times_steps"]
    for k in ("approach", "success_reached", "staydone_stop"):
        x = sx0 + sw * ts[k] / T
        bg.plot([x, x], [sy - 0.012, sy + strip_h + 0.012], color=NAVY if k == "staydone_stop" else INK, lw=1.3 if k == "staydone_stop" else 0.7, zorder=4)
        if k == "staydone_stop":
            bg.text(x + 0.02, sy - 0.02, f"stop {ts[k] / 20:.1f} s", ha="left", va="top", fontsize=5.4, color=NAVY, fontweight="bold")
        elif k == "success_reached":
            bg.text(x - 0.02, sy - 0.02, f"{ts[k] / 20:.1f} s", ha="right", va="top", fontsize=5.4, color=INK2)
        else:
            bg.text(x, sy - 0.02, f"{ts[k] / 20:.1f} s", ha="center", va="top", fontsize=5.4, color=INK2)
    att = I["attempts"]
    bg.text(xs[2] + fw, sy - 0.02, "same attempt if continued", ha="right", va="top", fontsize=5.4, color=INK2, style="italic")
    for c, key, ak in ((3, "staydone_stop", "staydone"), (4, "fixedcap_at520", "fixed_cap"), (5, "clock_robometer_stop", "clock_robometer")):
        bg.text(xs[c] + fw / 2, yb - 0.04, f"attempt {att[ak] + 1}, stop at {ts[key] / 20:.1f} s", ha="center", va="top", fontsize=5.6, color=INK2)
ly = 0.06; x = W / 2 - 2.6
for i, (col, t) in enumerate([(NOTYET, "goal not yet reached"), (BRAND, "goal holds"), (BAD, "undone if the policy continues"), (NAVY, "StayDone stop")]):
    x = [W / 2 - 2.75, W / 2 - 1.35, W / 2 - 0.3, W / 2 + 1.55][i]
    if t == "StayDone stop": bg.plot([x + 0.06, x + 0.06], [ly - 0.04, ly + 0.04], color=NAVY, lw=1.4)
    else: bg.add_patch(Rectangle((x, ly - 0.03), 0.14, 0.06, color=col, lw=0))
    bg.text(x + 0.19, ly, t, va="center", fontsize=6.2, color=INK)
save(fig, "fig4_qual")
print(W, H)
