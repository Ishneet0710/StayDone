"""GVL-8B rows for the verifier's matched RETRY table, using verifier/retry_matched.py functions unchanged
(same train-tuned threshold rule, q30/q50, order-averaged, instance bootstrap). TOPReward s_top re-run as a reproduction check.
Writes data/checks/retry_matched_gvl.txt (does not touch verifier outputs)."""
import sys, numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
import retry_matched as M
L = []; P = lambda s: (print(s, flush=True), L.append(s))
for pol in ("fastwam", "pi05"):
    Ytr, Yh = M.triples(pol, "train"), M.triples(pol, "heldout")
    full = lambda d, Y: {i for (i, k) in Y if all((i, j) in d for j in range(3))}
    sc = {nm: (M.ext(pol, "train", *a), M.ext(pol, "heldout", *a)) for nm, a in
          (("TOPReward-32B s_top (repro)", ("topreward_32b", "s_top")), ("GVL-8B final (mean last 3)", ("gvl_8b", "final")),
           ("GVL-8B last frame", ("gvl_8b", "last1")))}
    hinst = {i for (i, k) in Yh if all((i, j) in Yh for j in range(3))}
    common = sorted(hinst.intersection(*[full(he, Yh) for _, he in sc.values()]))
    first = np.mean([Yh[(i, j)] for i in common for j in range(3)]); orc = np.mean([max(Yh[(i, j)] for j in range(3)) for i in common])
    P(f"\n## [{pol}] matched RETRY (GVL add-on), common held-out instances {len(common)} (first attempt {100*first:.1f}, oracle any-of-3 {100*orc:.1f}, headroom {100*(orc-first):.1f})")
    for nm, (tr, he) in sc.items():
        tinst = sorted(full(tr, Ytr)); thr = M.pick(tr, Ytr, tinst)
        s, a, r, sp, per = M.run_retry(he, Yh, common, thr); lo, hi = M.boot(per)
        allv = [he[(i, j)] for i in common for j in range(3)]
        q = {qq: M.run_retry(he, Yh, common, np.quantile(allv, qq))[:4] for qq in (.3, .5)}
        P(f"  {nm:30s} train-tuned ({len(tinst)} train inst, thr {thr}): {100*s:.1f} ({a:.2f} att, {100*(s-first):+.1f}, {100*(s-first)/(orc-first):.0f}% headroom; rescued {r:.1f} spoiled {sp:.1f}) [CI {lo:+.1f},{hi:+.1f}]"
          f" | q30 {100*q[.3][0]:.1f} ({q[.3][1]:.2f}) | q50 {100*q[.5][0]:.1f} ({q[.5][1]:.2f})")
open("/mnt/nas/ishneet/qplan/data/checks/retry_matched_gvl.txt", "w").write("\n".join(L) + "\n")
