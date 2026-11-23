"""Summarise aoft_rc_checks.py output:  python aoft_rc_report.py <out>.npz"""
import sys, json
import numpy as np
z = np.load(sys.argv[1], allow_pickle=False)
w = z["w"]
names = sorted({k.split("/")[0] for k in z.files if k.count("/") == 2 and not k.startswith("meta/")}, key=lambda n: (n != "frozen", n))
dss = [d for d in ("train_success", "train_fail", "demos", "heldout_frozen") if f"meta/{d}/t" in z.files]


def wl(tok, valid):
    """training-style loss: per sample mean over valid positions, weighted over noise levels. tok [U,N,H], valid [N,H]"""
    v = valid.astype(float)
    per = (tok * v[None]).sum(2) / np.clip(v.sum(1), 1, None)[None]      # [U,N]
    keep = v.sum(1) > 0
    return float((per[:, keep] * w[:, None]).mean()) if keep.any() else float("nan")


def posmask(pad, sl):
    m = np.zeros_like(pad); m[:, sl] = True
    return m & ~pad


P = {"all": slice(0, 32), "pos0-9": slice(0, 10), "pos10-19": slice(10, 20), "pos20-31": slice(20, 32)}
print("noise-level weights", np.round(w, 3))
for ds in dss:
    pad = z[f"meta/{ds}/pad"]; ph = z[f"meta/{ds}/phase"]; t = z[f"meta/{ds}/t"]; fs = z[f"meta/{ds}/fs"]; ho = z[f"meta/{ds}/has_own"]
    N = len(t)
    print(f"\n=== {ds}  (N={N}; replan-phase records {int((ph == 0).sum())}; post-first-success records {int(((fs > 0) & (t >= fs)).sum())})")
    subsets = {"all records": np.ones(N, bool), "replan-phase (t%10==0)": ph == 0, "off-phase": ph != 0}
    if ds == "train_success":
        subsets["pre-success"] = t < fs; subsets["post-success"] = t >= fs
        subsets["replan-phase & pre-success"] = (ph == 0) & (t < fs); subsets["replan-phase & post-success"] = (ph == 0) & (t >= fs)
    for sn, sm in subsets.items():
        if not sm.any():
            continue
        print(f"  -- {sn} (n={int(sm.sum())})  executed-action target, loss by chunk position")
        for name in names:
            tok = z[f"{name}/{ds}/tok"][:, sm]
            row = "  ".join(f"{pn} {wl(tok, posmask(pad[sm], sl)):.4f}" for pn, sl in P.items())
            print(f"     {name:14s} {row}")
    if ho.any() and f"frozen/{ds}/tok_own" in z.files:
        print("  -- target = the frozen policy's own sampled chunk (all 32 positions / first 10)")
        for name in names:
            tok = z[f"{name}/{ds}/tok_own"]
            print(f"     {name:14s} all {wl(tok, np.ones(tok.shape[1:], bool)):.4f}  pos0-9 {wl(tok, posmask(np.zeros(tok.shape[1:], bool), P['pos0-9'])):.4f}")
    if ho.any():
        own = z[f"meta/{ds}/own_env"][ho]
        print("  -- 10-step sample (same seed, same inputs) vs the chunk the frozen policy produced at rollout time [env units]")
        for name in names:
            sm_ = z[f"{name}/{ds}/sample_env"][ho]; d = np.abs(sm_ - own)
            flip = (np.sign(sm_[:, :10, 6]) != np.sign(own[:, :10, 6])).mean()
            print(f"     {name:14s} |d| xyz pos0-9 {d[:, :10, :3].mean():.4f}  rot pos0-9 {d[:, :10, 3:6].mean():.4f}  gripper-sign flips pos0-9 {flip:.4f}  |"
                  f" xyz pos10-31 {d[:, 10:, :3].mean():.4f}  max|d| {d.max():.3f}  (n={int(ho.sum())})")
    # share of the initial (frozen) loss mass by position / phase
    tok = z[f"frozen/{ds}/tok"]; v = (~pad).astype(float)
    mass = (tok * v[None] * w[:, None, None]).mean(0)             # [N,H] weighted loss mass per token
    tot = mass.sum()
    print(f"  -- share of the frozen model's loss mass: positions 0-9 {mass[:, :10].sum()/tot:.3f} | 10-31 {mass[:, 10:].sum()/tot:.3f} |"
          f" replan-phase records {mass[ph == 0].sum()/tot:.3f} | replan-phase x positions 0-9 {mass[ph == 0][:, :10].sum()/tot:.3f}"
          + (f" | post-success records {mass[t >= fs].sum()/tot:.3f} | pre-success x replan-phase x pos 0-9 {mass[(ph == 0) & (t < fs)][:, :10].sum()/tot:.3f}" if ds == "train_success" else ""))
