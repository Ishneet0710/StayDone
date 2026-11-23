"""lists missing jobs per model (after sharded lanes)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
eps = C.episodes(); J = C.make_jobs(eps, ("full", "chunk", "lm0"))
for m in sorted(os.listdir(C.OUT)):
    d = f"{C.OUT}/{m}/jobs"
    if os.path.isdir(d):
        have = set(f[:-5] for f in os.listdir(d)); miss = [j["tag"] for j in J if j["tag"] not in have]
        print(m, "missing", len(miss), {k: sum(t.startswith(k) for t in miss) for k in ("full", "chunk", "lm0")})
