"""G1 undo pilot analysis. usage: analyze_g1.py RUN_DIR [NORM=250]
Per episode (trace npz succ/clauses/objpos): reached = any success in steps <= N; holds@N = success flag at step N (episode ended earlier by env.fail => not holding);
undo = reached and not holds@N; flicker = reached but success never held >= 10 consecutive steps (subset of undo or of non-reached-at-N);
held-then-lost = held >= 10 consecutive steps then lost before N.  moved>=2cm: displacement of the object between the first success and the first loss.
"""
import numpy as np, glob, json, sys, collections
D = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 250
TASKS = ["lift_pot", "lift_tray", "pack_box", "pick_single_book_from_table", "rotate_valve", "stack_single_book_shelf", "stack_two_blocks", "cube_handover"]
CL = {"lift_pot": ["pot_on_cab1", "pot_on_cab2", "pot_too_low", "pot_rot_bad"], "lift_tray": ["left_not_holding", "right_not_holding", "tray_on_table"],
      "pack_box": ["flap1_open", "flap2_open"], "pick_single_book_from_table": ["book_below_.77", "book_on_counter", "book_on_floor", "no_gripper_holding"],
      "rotate_valve": ["valve1_unrotated", "valve2_unrotated"], "stack_single_book_shelf": ["book_not_on_shelf", "gripper_holding"],
      "stack_two_blocks": ["bottom_off_table", "top_not_on_bottom", "top_on_table", "gripper_holding"]}
def viol(task, c):
    if task == "cube_handover":
        rh, lh, fl, ig = c; rec, giv = (rh, lh) if ig == 1 else (lh, rh)
        return [n for n, v in [("receiver_not_holding", not rec), ("giver_holding", giv), ("cube_on_floor", fl)] if v]
    return [n for n, v in zip(CL[task], c) if v]
def maxrun(s):
    m = c = 0
    for x in s: c = c + 1 if x else 0; m = max(m, c)
    return m
def disp(task, op, a, b):
    if task in ("pack_box", "rotate_valve"): return None
    if task == "stack_two_blocks": return float(max(np.linalg.norm(op[b, i:i+3] - op[a, i:i+3]) for i in (0, 3)))
    return float(np.linalg.norm(op[b] - op[a]))
rows = collections.defaultdict(list)
for f in sorted(glob.glob(D + "/trace/*.npz")):
    tag = f.split("/")[-1][:-4]; task = tag.rsplit("_", 2)[0]
    z = np.load(f); s = z["succ"]; c = z["clauses"]; op = z["objpos"]; T = len(s)
    sN = s[:N]; reached = bool(sN.any()); holds = bool(T >= N and s[N-1])
    r = dict(tag=tag, T=T, reached=reached, holds=holds, fail_early=T < N and not s.any() is None)
    r["ended_fail_before_N"] = bool(T < N)
    r["flicker"] = bool(reached and maxrun(s[:N]) < 10)
    r["undo"] = reached and not holds
    r["held_then_lost"] = bool(reached and maxrun(s[:N]) >= 10 and not holds)
    r["hold_end"] = bool(T >= N and s[min(T, int(round(N*1.5))) - 1])
    r["reached_ext"] = bool(s.any())
    if reached:
        fs = int(np.argmax(sN)); r["fs"] = fs
        lost = np.where(s[fs:] == 0)[0]
        if len(lost):
            l = fs + int(lost[0]); r["l"] = l; r["viol"] = viol(task, c[l]); r["disp"] = disp(task, op, fs, l)
    rows[task].append(r)
out = {}; A = collections.Counter()
hdr = f"{'task':28s} {'n':>3s} {'reached':>8s} {'holds@N':>8s} {'undo':>6s} {'flicker':>8s} {'held>=10,lost':>14s} {'fail<N':>7s} {'moved>=2cm/undo':>16s} {'holds@1.5N':>11s}"
print(hdr)
for t in TASKS:
    L = rows.get(t, [])
    if not L: continue
    n = len(L); R = sum(r["reached"] for r in L); H = sum(r["holds"] for r in L); U = sum(r["undo"] for r in L); F = sum(r["flicker"] for r in L)
    HL = sum(r["held_then_lost"] for r in L); FE = sum(r["ended_fail_before_N"] for r in L)
    und = [r for r in L if r["undo"] and r.get("disp") is not None]; mv = sum(r["disp"] >= 0.02 for r in und)
    mvs = f"{mv}/{len(und)}" if t not in ("pack_box", "rotate_valve") else "n/a"
    H15 = sum(r["hold_end"] for r in L)
    print(f"{t:28s} {n:3d} {R:4d} {100*R/n:3.0f}% {H:4d} {100*H/n:3.0f}% {U:3d}{100*U/n:4.0f}% {F:3d}{100*F/n:4.0f}% {HL:8d} {FE:7d} {mvs:>16s} {H15:6d} {100*H15/n:3.0f}%")
    out[t] = dict(n=n, reached=R, holds=H, undo=U, flicker=F, held_then_lost=HL, fail_before_N=FE, moved2cm=mv, undo_with_disp=len(und), holds_15N=H15)
    A.update(dict(n=n, reached=R, holds=H, undo=U, flicker=F, held_then_lost=HL, fail=FE, mv=mv, und=len(und), h15=H15))
    cnt = collections.Counter(tuple(r["viol"]) for r in L if r["undo"] and "viol" in r)
    print("     first-loss violated clauses:", {"+".join(k) or "none": v for k, v in cnt.most_common()})
n = A["n"]
print(f"{'ALL':28s} {n:3d} {A['reached']:4d} {100*A['reached']/n:3.0f}% {A['holds']:4d} {100*A['holds']/n:3.0f}% {A['undo']:3d}{100*A['undo']/n:4.0f}% {A['flicker']:3d}{100*A['flicker']/n:4.0f}% {A['held_then_lost']:8d} {A['fail']:7d} {A['mv']}/{A['und']} (pos tasks) {A['h15']:6d} {100*A['h15']/n:3.0f}%")
print(f"undo rate among reached: {A['undo']}/{A['reached']} = {A['undo']/max(1,A['reached']):.2f}")
json.dump(out, open(D + "/analysis_g1.json", "w"), indent=1)
