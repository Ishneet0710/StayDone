"""Robometer-4B PREFIX scoring: for each episode, score the video prefix frames[:t] for t = 50,100,...,700 using ONLY those frames
(same 16-frame uniform sampling within the prefix as the full-video score). Usage: python run_prefix.py SHARD NSHARDS  (RP_BASE/RP_OUT set outside).
Output: $RP_OUT/robometer_4b_prefix/jobs/prefix_<id>.json = {t: {prog_last, succ_last, succ_max}}.  Frame i = obs before step i+1."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
sh, ns = int(sys.argv[1]), int(sys.argv[2])
eps = [e for i, e in enumerate(C.episodes()) if i % ns == sh]
OD = f"{C.OUT}/robometer_4b_prefix/jobs"; os.makedirs(OD, exist_ok=True)
todo = [e for e in eps if not os.path.exists(f"{OD}/prefix_{e['id']}.json")]
print("shard", sh, "todo", len(todo), "of", len(eps), flush=True)
if not todo: sys.exit(0)
from models import REG
S = REG["robometer_4b"]()
for e in todo:
    t0 = time.time(); fr = C.load_frames(e["file"]); out = {}
    for t in range(50, len(fr) + 1, 50):
        r = S.score(fr[:t], None, e["instr"], "full")
        out[t] = dict(prog_last=r["comps"]["prog_last"], succ_last=r["comps"]["succ_last"], succ_max=r["comps"]["succ_max"])
    json.dump(dict(id=e["id"], nframes=len(fr), prefix=out, secs=time.time() - t0), open(f"{OD}/prefix_{e['id']}.json.tmp", "w"))
    os.rename(f"{OD}/prefix_{e['id']}.json.tmp", f"{OD}/prefix_{e['id']}.json"); print(e["id"], f"{time.time()-t0:.1f}s", flush=True)
