"""G2 hold test (same design as analyzeB.py). usage: analyze_g2.py RUN_DIR   (RUN_DIR/hold_trace, RUN_DIR/nohold_trace)
stop = first step at which success has held 10 consecutive steps. hold run: freeze last commanded ee targets + gripper for 100 steps after stop.
no-hold run: same seeds, same horizon, policy keeps acting; compare success at stop+100 (runs where stop is reached late are 'short' and excluded when len < stop+100)."""
import numpy as np, glob, collections, json, sys
sys.argv_ = sys.argv; D = sys.argv[1]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
def stop_idx(s, k=10):
    c = 0
    for i, x in enumerate(s):
        c = c + 1 if x else 0
        if c >= k: return i + 1
    return None
def load(d):
    o = {}
    for f in glob.glob(f"{D}/{d}/*.npz"):
        tag = f.split("/")[-1][:-4]; fam, seed, _ = tag.rsplit("_", 2); o[(fam, int(seed))] = np.load(f)
    return o
H, N = load("hold_trace"), load("nohold_trace")
CL = {"lift_pot": ["pot_on_cab1", "pot_on_cab2", "pot_too_low", "pot_rot_bad"], "lift_tray": ["left_not_holding", "right_not_holding", "tray_on_table"],
      "pack_box": ["flap1_open", "flap2_open"], "pick_single_book_from_table": ["book_below_.77", "book_on_counter", "book_on_floor", "no_gripper_holding"],
      "rotate_valve": ["valve1_unrotated", "valve2_unrotated"], "stack_single_book_shelf": ["book_not_on_shelf", "gripper_holding"],
      "stack_two_blocks": ["bottom_off_table", "top_not_on_bottom", "top_on_table", "gripper_holding"]}
def viol(t, c):
    if t == "cube_handover":
        rh, lh, fl, ig = c; rec, giv = (rh, lh) if ig == 1 else (lh, rh)
        return [n for n, v in [("receiver_not_holding", not rec), ("giver_holding", giv), ("cube_on_floor", fl)] if v]
    return [n for n, v in zip(CL[t], c) if v]
fams = sorted({f for f, _ in list(H) + list(N)})
tot = {f: collections.Counter() for f in fams}; brk = collections.defaultdict(collections.Counter)
for (fam, seed), z in H.items():
    t = tot[fam]; s = z["succ"]; si = stop_idx(s); t["hold_n"] += 1
    if si is None: t["hold_nostop"] += 1; continue
    t["hold_stop"] += 1
    if len(s) >= si + 100:
        e = s[si + 100 - 1]; t["hold_end"] += int(e); t["hold_all100"] += int(s[si:si + 100].all())
        if not e:
            j = si + int(np.argmax(s[si:si + 100] == 0)); brk[fam][tuple(viol(fam, z["clauses"][j]))] += 1
    else: t["hold_short"] += 1
for (fam, seed), z in N.items():
    t = tot[fam]; s = z["succ"]; si = stop_idx(s); t["nohold_n"] += 1
    if si is None: t["nohold_nostop"] += 1; continue
    t["nohold_stop"] += 1
    if len(s) >= si + 100: t["nohold_end"] += int(s[si + 100 - 1]); t["nohold_cnt"] += 1
    else: t["nohold_short"] += 1
print(f"{'task':28s} {'hold stopped/n':>15s} {'hold succ@s*+100':>17s} {'all100':>7s} | {'nohold stopped/n':>17s} {'succ@s*+100':>12s}")
A = collections.Counter()
for f, t in tot.items():
    print(f"{f:28s} {t['hold_stop']:>8d}/{t['hold_n']:<6d} {t['hold_end']:>8d}/{t['hold_stop']-t['hold_short']:<8d} {t['hold_all100']:>7d} | {t['nohold_stop']:>9d}/{t['nohold_n']:<7d} {t['nohold_end']:>6d}/{t['nohold_cnt']:<5d}")
    A.update(t)
print(f"{'ALL':28s} {A['hold_stop']:>8d}/{A['hold_n']:<6d} {A['hold_end']:>8d}/{A['hold_stop']-A['hold_short']:<8d} {A['hold_all100']:>7d} | {A['nohold_stop']:>9d}/{A['nohold_n']:<7d} {A['nohold_end']:>6d}/{A['nohold_cnt']:<5d}")
print("hold-phase first-loss clauses of broken holds:"); [print(" ", f, {"+".join(k): v for k, v in c.items()}) for f, c in brk.items()]
json.dump({f: dict(t) for f, t in tot.items()}, open(D + "/analysis_g2.json", "w"), indent=1)
