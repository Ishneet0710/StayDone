"""Completeness check for verifier/topreward_prefix against tp_jobs_train_fresh.json: per run counts, missing, NaN/bad files."""
import json, math, collections
from pathlib import Path
V = Path("/mnt/nas/ishneet/qplan/verifier")
RUNS = {("fastwam", "train"): "fresh_fixedH", ("pi05", "train"): "pi05_fixedH", ("fastwam", "fresh"): "fastwam_fresh_test", ("pi05", "fresh"): "pi05_fresh_test"}
J = json.load(open(V / "tp_jobs_train_fresh.json"))
st = collections.defaultdict(lambda: dict(jobs=0, ok=0, missing=0, bad=0, eps=set(), secs=0.0)); miss = []
for j in J:
    run = RUNS[(j["policy"], j["split"])]; s = st[run]; s["jobs"] += 1; s["eps"].add((j["task_id"], j["trial"]))
    f = V / "topreward_prefix" / run / f"task{j['task_id']}_trial{j['trial']}_c{j['cut']}.json"
    if not f.exists(): s["missing"] += 1; miss.append(f.name); continue
    try:
        d = json.loads(f.read_text()); c = d["comps"]
        assert all(math.isfinite(c[k]) for k in ("s_top", "yn", "m_last")) and d["cut"] == j["cut"]
        s["ok"] += 1; s["secs"] += d["secs"]
    except Exception: s["bad"] += 1; miss.append("BAD " + f.name)
for run, s in st.items():
    print(f"{run:20s} episodes {len(s['eps'])} jobs {s['jobs']} ok {s['ok']} missing {s['missing']} bad {s['bad']} gpu-pair-hours {s['secs']/3600:.1f}")
print("total ok", sum(s["ok"] for s in st.values()), "of", len(J)); print("first missing/bad:", miss[:10])
