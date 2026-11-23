"""Zero-training control: a VLM asked about the LAST IMAGE only (agentview, current observation):
  "Is the task '<instruction>' completed in this image? Answer yes or no."  score = logp(Yes) - logp(No) of the first answer token.
Backbone = TOPReward-32B's backbone (Qwen/Qwen3-VL-32B-Instruct, as in reward_panel), or --model Qwen/Qwen3-VL-8B-Instruct.
Instruction = clean LIBERO-10 base-task instruction (as in the reward panel).  Frames = video frame t = obs after t steps.
usage (topreward_env): CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 python vlm_lastimg.py --jobs FILE --tag yn32 [--maxmem 30,36] [--profile 100]
jobs file: json list of {policy, split, task_id, trial, frames:[t...]};  out: verifier/vlm/<tag>/<run>/task<t>_trial<k>.json {t: score}"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, "/mnt/nas/ishneet/qplan/reward_panel/code")
from common import TASKS
from PIL import Image
import cv2
import importlib.util as _iu
_sp = _iu.spec_from_file_location("vcommon", "/mnt/nas/ishneet/qplan/verifier/common.py"); VC = _iu.module_from_spec(_sp); _sp.loader.exec_module(VC)
torch.set_num_threads(4)


def frames_of(video, ts):
    c = cv2.VideoCapture(video); out = {}; i = 0; need = set(ts); mx = max(ts)
    while i <= mx:
        ok, im = c.read()
        if not ok: break
        if i in need: out[i] = Image.fromarray(cv2.cvtColor(im[:, :256], cv2.COLOR_BGR2RGB))
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs"); ap.add_argument("--tag", default="yn32")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-32B-Instruct"); ap.add_argument("--maxmem", default="")
    ap.add_argument("--profile", type=int, default=0); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    ng = torch.cuda.device_count()
    mm = {i: f"{x}GiB" for i, x in enumerate(a.maxmem.split(","))} if a.maxmem else {i: "44GiB" for i in range(ng)}
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                            device_map="auto", max_memory=mm).eval()
    proc = AutoProcessor.from_pretrained(a.model); tok = proc.tokenizer; tok.padding_side = "left"
    yid = {w: tok(w, add_special_tokens=False)["input_ids"][0] for w in ("Yes", "No", "yes", "no")}
    jobs = json.load(open(a.jobs))[a.shard::a.nshards]
    t_start, nq = time.time(), 0; _vcache = {}
    for jb in jobs:
        run = VC.RUNS[(jb["policy"], jb["split"])]
        od = VC.V / "vlm" / a.tag / run; od.mkdir(parents=True, exist_ok=True)
        of = od / f"task{jb['task_id']}_trial{jb['trial']}.json"
        prev = json.load(open(of)) if of.exists() else {}
        need = [t for t in jb["frames"] if str(t) not in prev]
        if not need and not a.profile: continue
        jb = dict(jb, frames=need)
        if run not in _vcache: _vcache[run] = VC.videos(run)
        vid = _vcache[run].get((jb["task_id"], jb["trial"]))
        if vid is None: continue
        fr = frames_of(vid, jb["frames"]); instr = TASKS[VC.BASE[jb["task_id"]]]
        q = f"Is the task '{instr}' completed in this image? Answer yes or no."
        ts = sorted(fr); res = {int(k): v for k, v in prev.items()}
        for i in range(0, len(ts), a.bs):
            bt = ts[i:i + a.bs]
            msgs = [[{"role": "user", "content": [{"type": "image", "image": fr[t]}, {"type": "text", "text": q}]}] for t in bt]
            chats = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            inp = proc(text=chats, images=[fr[t] for t in bt], return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                lp = torch.log_softmax(model(**inp).logits[:, -1].float(), -1).cpu()
            for t, l in zip(bt, lp):
                res[int(t)] = dict(yn=float(l[yid["Yes"]] - l[yid["No"]]), yn_any=float(torch.logsumexp(l[[yid["Yes"], yid["yes"]]], 0) - torch.logsumexp(l[[yid["No"], yid["no"]]], 0)),
                                   p_yes=float(l[yid["Yes"]].exp()), p_no=float(l[yid["No"]].exp()))
            nq += len(bt)
        if not a.profile:
            json.dump(res, open(str(of) + ".tmp", "w")); os.rename(str(of) + ".tmp", of)
        else:
            print(json.dumps({k: round(v["yn"], 2) for k, v in list(res.items())[:8]}), f"p_yes+p_no={res[ts[0]]['p_yes']+res[ts[0]]['p_no']:.3f}")
        if a.profile and nq >= a.profile:
            break
    dt = time.time() - t_start
    print(f"queries {nq} in {dt:.1f}s -> {dt/max(nq,1):.3f} s/query (incl. video decode)", flush=True)


if __name__ == "__main__":
    main()
