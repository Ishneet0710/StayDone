"""VLM-8B yes/no judge on FULL episodes (panel YesNo model + prompt + frame sampling sample_idx(T), i.e. identical to
run_model.py kind=full), additionally recording P(yes), P(no). Writes panel-compatible job files:
data/rollouts/RUN/reward_scores/trialK/yesno_8b/jobs/full_<ID>.json  {comps: {yes, yn_logit, p_yes, p_no}, text}
  CUDA_VISIBLE_DEVICES=g python yesno_full.py RUN SHARD NSHARDS     (panel env + topreward_env)"""
import json, os, sys, time
sys.path.insert(0, "/mnt/nas/ishneet/qplan/reward_panel/code")
import numpy as np
import common as C

RUN, SH, NS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ROOT = f"/mnt/nas/ishneet/qplan/data/rollouts/{RUN}"
jobs = []
for k in range(3):
    C.BASE = f"{ROOT}/panel/trial{k}"
    if os.path.exists(C.BASE + "/episode_log.jsonl"):
        jobs += [(k, e) for e in C.episodes()]
jobs = [j for i, j in enumerate(jobs) if i % NS == SH]
out = lambda k, e: f"{ROOT}/reward_scores/trial{k}/yesno_8b/jobs/full_{e['id']}.json"
todo = [(k, e) for k, e in jobs if not os.path.exists(out(k, e))]
print(RUN, "shard", SH, "todo", len(todo), "of", len(jobs), flush=True)
if not todo:
    sys.exit(0)
import torch
from models import REG, vid
S = REG["yesno_8b"]()
for k, e in todo:
    t0 = time.time()
    C.BASE = f"{ROOT}/panel/trial{k}"
    fr = C.load_frames(e["file"]); T = len(fr); idx = C.sample_idx(T); sub = [fr[i] for i in idx]
    txt, sc, _ = S.q.generate([vid(sub), {"type": "text", "text": f"The video shows a robot trying to perform this task: \"{e['instr']}\". Did the robot successfully complete the task? Answer with only Yes or No."}], max_new_tokens=4, scores=True)
    lp = torch.log_softmax(sc[0][0].float(), -1); ly, ln = lp[S.yid].item(), lp[S.nid].item()
    r = dict(comps=dict(yes=1.0 if txt.strip().lower().startswith("yes") else 0.0, yn_logit=ly - ln,
                        p_yes=float(np.exp(ly)), p_no=float(np.exp(ln))), text=txt, tag=f"full_{e['id']}", id=e["id"],
             T=T, kind="full", secs=time.time() - t0)
    os.makedirs(os.path.dirname(out(k, e)), exist_ok=True)
    json.dump(r, open(out(k, e) + ".tmp", "w")); os.rename(out(k, e) + ".tmp", out(k, e))
    print(f"trial{k} {e['id']} {time.time()-t0:.1f}s", flush=True)
