"""Build hold-replay stop lists for an alt-input head's own STOP rule on fresh (skip stops already replayed)."""
import json, sys
sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from common import *
from crossfit2 import first_fire, CHECKS
import numpy as np
inp = sys.argv[1]; HD = Q / "data/checks/fresh_hold"; HC = Q / "data/checks/fresh_hold_custom"
lock = json.loads((V / "crossfit_alt" / f"{inp}_locked.json").read_text())
for pol in ("fastwam", "pi05"):
    lg = json.loads((V / "crossfit_alt" / f"{inp}_fresh_logits_{pol}.json").read_text()); rule = lock[pol]["rule"]; J = {}; reuse = 0
    for key, d in lg.items():
        t_, k = map(int, key.split("_"))
        if rule["k"] == 0: s = 520
        else:
            sc = np.array([d[str(t)] for t in CHECKS]); j = int(first_fire(sc, rule["k"], np.array([rule["thr"]]))[0]); s = CHECKS[j] if j < len(CHECKS) else 520
        h = json.load(open(HD / pol / (f"{t_}.json" if k == 0 else f"{t_}_t{k}.json")))
        if any(h[n]["stop"] == s for n in ("staydone", "pertask_T", "fixed520")): reuse += 1; continue
        f = HC / "oracle" / pol / f"{t_}_t{k}.json"
        if f.exists() and json.load(open(f))["stop"] == s: reuse += 1; continue
        J[key] = s
    json.dump(J, open(V / f"{inp}_stops_{pol}.json", "w")); print(inp, pol, "replays needed", len(J), "reused", reuse)
