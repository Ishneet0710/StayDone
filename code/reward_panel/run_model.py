"""python run_model.py MODEL SHARD NSHARDS [kinds comma list] [max_jobs]  (CUDA_VISIBLE_DEVICES set outside)"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
model, sh, ns = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
kinds = sys.argv[4].split(",") if len(sys.argv) > 4 else ["full", "chunk", "lm0", "lm1"]
maxj = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9
eps = C.episodes(); byf = {e["file"]: e for e in eps}
jobs = C.make_jobs(eps, kinds)
jobs = [j for i, j in enumerate(jobs) if i % ns == sh][:maxj]
OD = f"{C.OUT}/{model}/jobs"; os.makedirs(OD, exist_ok=True)
todo = [j for j in jobs if not os.path.exists(f"{OD}/{j['tag']}.json")]
print(model, "shard", sh, "todo", len(todo), "of", len(jobs), flush=True)
if os.environ.get('RP_REVERSE'): todo = todo[::-1]
if not todo: sys.exit(0)
from models import REG
S = REG[model](); cache = {}
for j in todo:
    if os.path.exists(f"{OD}/{j['tag']}.json"): continue
    e = byf[j["file"]]; t0 = time.time()
    if j["file"] not in cache: cache.clear(); cache[j["file"]] = C.load_frames(j["file"])
    fr = cache[j["file"]]; T = min(j["T"] or len(fr), len(fr)); fr = fr[:T]
    import torch; torch.cuda.synchronize()
    t1 = time.time(); r = S.score(fr, C.sample_idx(T), e["instr"], "chunk" if j["kind"] == "chunk" else "full")
    torch.cuda.synchronize(); dt = time.time() - t1
    r.update(tag=j["tag"], id=e["id"], T=T, Tfull=len(cache[j["file"]]), kind=j["kind"], secs=dt, ngpu=S.ngpu, gpu_secs=dt * S.ngpu)
    json.dump(r, open(f"{OD}/{j['tag']}.json.tmp", "w")); os.rename(f"{OD}/{j['tag']}.json.tmp", f"{OD}/{j['tag']}.json")
    print(j["tag"], f"{dt:.1f}s", flush=True)
