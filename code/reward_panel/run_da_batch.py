"""batched D&A: python run_da_batch.py SHARD NSHARDS BATCH [kinds]  (GPU via CUDA_VISIBLE_DEVICES)"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
sh, ns, B = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); kinds = (sys.argv[4] if len(sys.argv) > 4 else "full,chunk,lm0").split(",")
maxj = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9
eps = C.episodes(); byf = {e["file"]: e for e in eps}
OD = f"{C.OUT}/da_8b/jobs"; os.makedirs(OD, exist_ok=True)
jobs = [j for i, j in enumerate(C.make_jobs(eps, kinds)) if i % ns == sh]
todo = [j for j in jobs if not os.path.exists(f"{OD}/{j['tag']}.json")][:maxj]
if os.environ.get("RP_REVERSE"): todo = todo[::-1]
print("da batch todo", len(todo), flush=True)
if not todo: sys.exit(0)
from models import DA
import torch
S = DA("Qwen/Qwen3-VL-8B-Instruct")
def prep(j):
    e = byf[j["file"]]; fr = C.load_frames(j["file"]); T = min(j["T"] or len(fr), len(fr)); fr = fr[:T]
    n = S.NF_CHUNK if j["kind"] == "chunk" else S.NF
    return e, fr, C.uniform_idx(T, n), T
# group by number of frames (batch needs equal n); kinds processed in given order
i = 0
while i < len(todo):
    batch = []; n0 = None
    while i < len(todo) and len(batch) < B:
        j = todo[i]
        if os.path.exists(f"{OD}/{j['tag']}.json"): i += 1; continue
        e, fr, sel, T = prep(j)
        if n0 is None: n0 = (len(sel), j["kind"] == "chunk")
        if (len(sel), j["kind"] == "chunk") != n0: break
        batch.append((j, e, fr, sel, T)); i += 1
    if not batch: continue
    torch.cuda.synchronize(); t0 = time.time()
    out = S.run_batch([(fr, sel, e["instr"]) for j, e, fr, sel, T in batch])
    torch.cuda.synchronize(); dt = time.time() - t0
    for (j, e, fr, sel, T), (prog, info) in zip(batch, out):
        chunk = j["kind"] == "chunk"
        if prog is None: r = dict(steps=[], prog=[], invalid=True, info=info) if chunk else dict(comps=dict(final=float("nan")), invalid=True, info=info)
        elif chunk: r = dict(steps=[s + 1 for s in sel], prog=prog, info=info)
        else: r = dict(comps=dict(final=float(prog[-1]), last2=float(sum(prog[-2:]) / 2)), prog=prog, info=info)
        r.update(tag=j["tag"], id=e["id"], T=T, Tfull=len(fr), kind=j["kind"], secs=dt / len(batch), ngpu=1, gpu_secs=dt / len(batch), batched=len(batch))
        json.dump(r, open(f"{OD}/{j['tag']}.json.tmp", "w")); os.rename(f"{OD}/{j['tag']}.json.tmp", f"{OD}/{j['tag']}.json")
    print(len(batch), "jobs", f"{dt:.1f}s ({dt/len(batch):.1f}s/job)", flush=True)
