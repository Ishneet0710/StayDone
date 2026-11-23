"""Prefix scoring with the panel's VLM judges, ATTEMPT 1 (trial 0) only, using ONLY frames [0, t):
  yesno_8b      (panel YesNo: Qwen3-VL-8B, same prompt; frames = panel sample_idx(t): every 10 steps + last)
                t = 50..700 step 50 -> keys t, yes (generated answer 0/1), p_yes, p_no, yn_logit (log P(Yes)-log P(No))
  topreward_32b (panel TopReward, Qwen3-VL-32B, same sampling)  t = 100..700 step 100 -> keys t, s_top, yn, m_last
Usage (panel env + topreward_env):  CUDA_VISIBLE_DEVICES=g python prefix_vlm.py MODEL RUN [SHARD NSHARDS]
Output: data/rollouts/RUN/prefix_scores/MODEL/trial0_task<ID>.json (resumable)."""
import json, os, sys, time
sys.path.insert(0, "/mnt/nas/ishneet/qplan/reward_panel/code")
import numpy as np
import common as C

MODEL, RUN = sys.argv[1], sys.argv[2]
SH, NS = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
ROOT = f"/mnt/nas/ishneet/qplan/data/rollouts/{RUN}"
C.BASE = f"{ROOT}/panel/trial0"
OUT = f"{ROOT}/prefix_scores/{MODEL}"; os.makedirs(OUT, exist_ok=True)
STEPS = list(range(50, 701, 50)) if MODEL == "yesno_8b" else list(range(100, 701, 100))
eps = [e for i, e in enumerate(C.episodes()) if i % NS == SH]
todo = [e for e in eps if not os.path.exists(f"{OUT}/trial0_task{e['id']}.json")]
print(MODEL, RUN, "todo", len(todo), "of", len(eps), flush=True)
if not todo:
    sys.exit(0)
import torch
from models import REG, vid
S = REG[MODEL]()


def yesno(sub, instr):
    """Same call as models.YesNo.judge, also returning P(yes), P(no)."""
    txt, sc, _ = S.q.generate([vid(sub), {"type": "text", "text": f"The video shows a robot trying to perform this task: \"{instr}\". Did the robot successfully complete the task? Answer with only Yes or No."}], max_new_tokens=4, scores=True)
    lp = torch.log_softmax(sc[0][0].float(), -1)
    ly, ln = lp[S.yid].item(), lp[S.nid].item()
    return (1.0 if txt.strip().lower().startswith("yes") else 0.0), float(np.exp(ly)), float(np.exp(ln)), ly - ln


for e in todo:
    t0 = time.time()
    fr = C.load_frames(e["file"])
    r = {"t": [], "n_frames": len(fr)}
    for t in STEPS:
        if t > len(fr):
            break
        idx = C.sample_idx(t)
        if MODEL == "yesno_8b":
            y, py, pn, lg = yesno([fr[i] for i in idx], e["instr"])
            for k, v in (("yes", y), ("p_yes", py), ("p_no", pn), ("yn_logit", lg)):
                r.setdefault(k, []).append(v)
        else:
            c = S.score(fr[:t], idx, e["instr"], "full")["comps"]
            for k in ("s_top", "yn", "m_last"):
                r.setdefault(k, []).append(float(c[k]))
        r["t"].append(t)
    tmp = f"{OUT}/.trial0_task{e['id']}.json.tmp"
    json.dump(r, open(tmp, "w")); os.rename(tmp, f"{OUT}/trial0_task{e['id']}.json")
    print(f"task{e['id']} {time.time()-t0:.1f}s", flush=True)
