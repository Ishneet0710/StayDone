"""Per-attempt metadata: variation setting, fail step (controllers never see fail/unhealthy; an attempt that ends on fail
before a controller's stop is a failure for that controller), first success, length. out: feats/<split>_meta.json"""
import json, glob, sys
from pathlib import Path
R = Path("/mnt/nas/ishneet/qplan/roboeval")
for sp in sys.argv[1:]:
    rows = []
    for f in sorted(glob.glob(str(R / "runs/coll" / sp / "s*/episodes.jsonl"))):
        for l in open(f):
            e = json.loads(l); c = e["cont"]
            term = c["final_termination"]
            rows.append({"tag": c["tag"], "family": e["family"], "variation": e["variation"], "variation_short": "PR", "seed": e["seed"], "attempt": e.get("repeat", 0),
                         "steps": e["steps"], "N": c["norm_steps"], "horizon": c["max_steps"], "termination": term,
                         "fail_step": e["steps"] if term in ("fail", "unhealthy") else -1, "first_success": c["first_success"],
                         "init_hash": c["init_hash"], "overrides": e.get("overrides"), "client": e.get("client")})
    json.dump({"robo_eval_commit": "c8b7959 (RoboEval submodule, branch corl2026-challenge)", "solution_commit": "05b530d (IliaLarchenko/RoboEvalSolution)",
               "settings": "configs/settings.json --best, num_candidates 6 server, CLAMP episode_step at N, horizon 1.5N", "rows": rows}, open(R / "feats" / f"{sp}_meta.json", "w"))
    import collections
    t = collections.Counter((r["family"], r["termination"]) for r in rows)
    print(sp, len(rows), "attempts; terminations by (task, kind):", dict(t))
