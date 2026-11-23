"""Scorers. Each: score(frames, idx, instr, kind) -> dict.  frames = all PIL frames (already truncated to T), idx = sampled env-step indices.
kind 'chunk' returns {'steps': [...env step per point], 'prog': [...]}; other kinds return {'comps': {name: float}, ...}."""
import re, json, random, numpy as np, torch, time
from common import sample_idx, uniform_idx
PRE = "The above video shows a robot manipulation trajectory that completes the following task: "

def vid(frames): return {"type": "video", "video": frames, "fps": 2.0}
def prefix_lengths(n, k=15): return sorted({int(x) for x in np.linspace(1, n, min(k, n), dtype=int)})

# ---------------- 1. TOPReward (official prompt construction, App. C of paper; identical to gate1b) ----------------
class TopReward:
    def __init__(self, model_id):
        from qwen_base import Qwen
        self.q = Qwen(model_id); tok = self.q.tok
        last = lambda s: tok(s, add_special_tokens=False)["input_ids"][-1]
        self.ids = {w: last("is: " + w) for w in ["True", "False", "Yes", "No"]}; self.ngpu = self.q.ngpu
    def _lp(self, sub, text, words):
        lp = self.q.next_logprobs([vid(sub), {"type": "text", "text": PRE}], text)
        return {w: lp[self.ids[w]].item() for w in words}
    def margin(self, sub, instr):
        r = self._lp(sub, f"{instr} Decide whether the above statement is True or not. The answer is:", ["True", "False"]); return r["True"] - r["False"]
    def yn(self, sub, instr):
        r = self._lp(sub, f"{instr} Did the robot complete this task? Answer Yes or No. The answer is:", ["Yes", "No"]); return r["Yes"] - r["No"]
    def score(self, frames, idx, instr, kind):
        sub = [frames[i] for i in idx]; n = len(sub)
        if kind == "chunk":
            return dict(steps=[idx[p - 1] + 1 for p in range(1, n + 1)], prog=[self.margin(sub[:p], instr) for p in range(1, n + 1)])
        pl = prefix_lengths(n); m = [self.margin(sub[:p], instr) for p in pl]; yn = self.yn(sub, instr)
        return dict(comps=dict(s_top=float(np.mean(m[-3:]) - np.mean(m[:3])), yn=yn, m_last=m[-1]), m=m)

# ---------------- 6. plain yes/no judge (generated answer) ----------------
class YesNo:
    def __init__(self, model_id="Qwen/Qwen3-VL-8B-Instruct"):
        from qwen_base import Qwen
        self.q = Qwen(model_id); self.ngpu = self.q.ngpu; tok = self.q.tok
        self.yid = tok("Yes", add_special_tokens=False)["input_ids"][0]; self.nid = tok("No", add_special_tokens=False)["input_ids"][0]
    def judge(self, sub, instr):
        txt, sc, _ = self.q.generate([vid(sub), {"type": "text", "text": f"The video shows a robot trying to perform this task: \"{instr}\". Did the robot successfully complete the task? Answer with only Yes or No."}], max_new_tokens=4, scores=True)
        lp = torch.log_softmax(sc[0][0].float(), -1)
        return (1.0 if txt.strip().lower().startswith("yes") else 0.0), (lp[self.yid] - lp[self.nid]).item(), txt
    def score(self, frames, idx, instr, kind):
        sub = [frames[i] for i in idx]; n = len(sub)
        if kind == "chunk":
            r = [self.judge(sub[:p], instr) for p in range(1, n + 1)]
            return dict(steps=[idx[p - 1] + 1 for p in range(1, n + 1)], prog=[x[0] for x in r], aux_logit=[x[1] for x in r])
        b, lg, txt = self.judge(sub, instr)
        return dict(comps=dict(yes=b, yn_logit=lg), text=txt)

# ---------------- 4. RoboReward (teetone/RoboReward-4B|8B; model-card prompt; expected score over digits 1-5) ----------------
RR_PROMPT = """Given the task, assign a discrete progress score reward (1,2,3,4,5) for the robot in the video in the format: ANSWER: <score>
Rubric for end-of-episode progress (judge only the final state without time limits):
1 - No Success: Final state shows no goal-relevant change for the command.
2 - Minimal Progress: Final state shows a small but insufficient change toward the goal.
3 - Partial Completion: The final state shows good progress toward the goal but violates more than one requirement or a major requirement.
4 - Near Completion: Final state is correct in region and intent but misses a single minor requirement.
5 - Perfect Completion: Final state satisfies all requirements.

Task: """
class RoboReward:
    def __init__(self, model_id):
        from qwen_base import Qwen
        self.q = Qwen(model_id); self.ngpu = self.q.ngpu; tok = self.q.tok
        self.dig = [tok(str(d), add_special_tokens=False)["input_ids"][0] for d in range(1, 6)]
    def rate(self, sub, instr):
        txt, sc, ids = self.q.generate([vid(sub), {"type": "text", "text": RR_PROMPT + instr}], max_new_tokens=10, scores=True)
        # position of the digit token in the generated sequence
        pos = next((i for i, t in enumerate(ids.tolist()) if t in self.dig), None)
        if pos is None: return float("nan"), float("nan"), txt
        p = torch.softmax(sc[pos][0].float()[self.dig], -1).cpu().numpy()
        return float((p * np.arange(1, 6)).sum()), float(self.dig.index(ids[pos].item()) + 1), txt
    def score(self, frames, idx, instr, kind):
        sub = [frames[i] for i in idx]; n = len(sub)
        if kind == "chunk":
            r = [self.rate(sub[:p], instr) for p in range(1, n + 1)]
            return dict(steps=[idx[p - 1] + 1 for p in range(1, n + 1)], prog=[x[0] for x in r], argmax=[x[1] for x in r])
        e, a, txt = self.rate(sub, instr)
        return dict(comps=dict(exp_score=e, argmax_score=a), text=txt)

# ---------------- 2. GVL zero-shot, OpenGVL prompt (default prompt + default prompt_phrases, regex mapper) ----------------
GVL_TEMPLATE = ("You are an expert roboticist tasked to predict task completion percentages for frames of a robot for the task of {instruction}.\n"
  "The task completion percentages are between 0 and 100, where 100 corresponds to full task completion.\n"
  "The frames may be in random order; reason about each frame independently when estimating completion.\n")
PCT = re.compile(r"(-?\d+(?:\.\d+)?)\s*%")
class GVL:
    NF, NF_CHUNK = 20, 30
    def __init__(self, model_id="Qwen/Qwen3-VL-8B-Instruct"):
        from qwen_base import Qwen
        self.q = Qwen(model_id); self.ngpu = self.q.ngpu
    def content(self, frames, sel, order, instr):
        c = [{"type": "text", "text": GVL_TEMPLATE.format(instruction=instr)}, {"type": "text", "text": "Initial robot scene:"},
             {"type": "image", "image": frames[0]}, {"type": "text", "text": "In the initial robot scene, the task completion percentage is 0%."},
             {"type": "text", "text": f"Now, for the task of {instr}, output the task completion percentage for the following frames that are presented in random order. For each frame, format your response as follow: Frame {{i}}: Task Completion Percentages:{{}}%"},
             {"type": "text", "text": "Be rigorous and precise; percentage reflects task completion."}, {"type": "text", "text": "Remember: frames are in random order."}]
        for k, o in enumerate(order):
            c += [{"type": "text", "text": f"Frame {k+1}:"}, {"type": "image", "image": frames[sel[o]]}, {"type": "text", "text": ""}]
        return c
    def run(self, frames, sel, instr, seed):
        n = len(sel); rng = random.Random(seed); err = 0
        for attempt in range(3):
            order = list(range(n)); rng.shuffle(order)       # order[k] = temporal index shown as presented frame k
            txt = self.q.generate(self.content(frames, sel, order, instr), max_new_tokens=n * 40 + 100, do_sample=attempt > 0, temperature=0.5)
            v = [float(x) for x in PCT.findall(txt) if 0 <= float(x) <= 100]
            if len(v) == n + 0 or len(v) > n:   # model may echo the 0% anchor -> take last n
                v = v[-n:]
                prog = np.zeros(n); prog[order] = v         # un-shuffle to temporal order
                return prog.tolist(), attempt
            err += 1
        return None, err
    def score(self, frames, idx, instr, kind):
        T = len(frames); n = self.NF_CHUNK if kind == "chunk" else self.NF
        sel = uniform_idx(T, n); prog, att = self.run(frames, sel, instr, seed=T)
        if prog is None: return dict(comps=dict(final=float("nan")), invalid=True) if kind != "chunk" else dict(steps=[], prog=[], invalid=True)
        if kind == "chunk": return dict(steps=[s + 1 for s in sel], prog=prog, retries=att)
        return dict(comps=dict(final=float(np.mean(prog[-3:])), last1=prog[-1]), prog=prog, retries=att)

# ---------------- 5. D&A (arXiv 2611.03622), prompts from App. XV-B (grounding -> grounded description -> assessment) ----------------
DA_GROUND = """<role>
You are an expert in object recognition.
</role>
<task>
1. all_objects: list objects that are in the video.
2. are some objects relevant to the following task? Task: "{task}" If yes, list them in task_objects. If no, return an empty list for task_objects.
</task>
<output_format>
Respond with a list of objects in the following JSON format:
[
{{
"all_objects": [str, str, ...],
"task_objects": [str, str, ...],
}}
]
</output_format>"""
DA_DESC = """<role>
You are an expert in scene understanding. Provide highly detailed descriptions including the robot and state of the following objects {objects} at each timestep. Describe robot motion and distance between robot and objects.
Without looking at the rest of the video, describe the scene in the first and last frame to ground the descriptions.
</role>
<constraints>
- The video may be captured from either a third-person or wrist-mounted (robot POV) camera.
- Do not make any judgement about what the robot is trying to accomplish. The robot is imperfect and might do things that don't make any sense to you.
- Describe the scene as objectively as possible.
</constraints>
<output_format>
Respond with exactly {N} descriptions, where {N} is the number of video frames. There is only one string per frame. in the following JSON format:
[
{{
"description_first_frame": str,
"description_last_frame": str,
"descriptions": [str, str, ...],
}}
]
</output_format>"""
DA_ASSESS = """Task:
"{task}"
Scene descriptions:
{description}
1. The task text fixes which objects count (category, color, shape, and wording). Scene descriptions are the only evidence of what is in the environment. Do not "ground" the task by renaming scene objects to match the task.
2. For each object the task requires, it may be tied only to scene mentions that refer to that same entity without contradiction. Do not substitute a different object because it could serve the same role. If attributes in the scene conflict with the task's description of that object, or no clear referent exists, treat that requirement as absent.
3. You may align short paraphrases across timesteps only when they plainly denote the same physical object already present in the scene--not to map task nouns onto other objects.
4. If ALL required objects are absent by these rules, the task cannot be completed in this scene: use all 0% progress and explain in "completion state". Otherwise define precisely what the environment would look like if the task were FULLY and COMPLETELY finished (not started, not halfway, entirely done). Reward partial progress if the task is only partially completed and some required objects are present.
5. For each timestep, reason about the % progress towards that fully completed state.
6. Progress is defined as % progress towards the fully completed state. Progress does not have to be monotonic, i.e., the robot can reverse progress.
Respond with a list of progress values (ordered by frame) in the following JSON format:
[
{{
"completion state": str,
"progress": [int, int, ...]
}}
]
Before you respond, reflect whether the task is actually fully completed, otherwise adjust the progress values!"""
def _json_list(txt):
    m = re.search(r"\[.*\]", txt, flags=re.S)
    if not m: return None
    try: return json.loads(m.group(0))
    except Exception: return None
class DA:
    NF, NF_CHUNK = 16, 24
    def __init__(self, model_id="Qwen/Qwen3-VL-8B-Instruct"):
        from qwen_base import Qwen
        self.q = Qwen(model_id); self.ngpu = self.q.ngpu
    def imgs(self, frames, sel):
        c = []
        for k, i in enumerate(sel): c += [{"type": "text", "text": f"Frame {k+1}:"}, {"type": "image", "image": frames[i]}]
        return c
    def run(self, frames, sel, instr):
        n = len(sel); im = self.imgs(frames, sel); info = {}
        g = _json_list(self.q.generate(im + [{"type": "text", "text": DA_GROUND.format(task=instr)}], max_new_tokens=300))
        try: objs = ", ".join(g[0]["all_objects"]) if g else ""
        except Exception: objs = ""
        info["objects"] = objs
        desc = None
        for attempt in range(2):
            raw = self.q.generate(im + [{"type": "text", "text": DA_DESC.format(objects=objs, N=n)}], max_new_tokens=n * 70 + 200, do_sample=attempt > 0, temperature=0.3)
            d = _json_list(raw)
            try: desc = d[0]["descriptions"] if d else None
            except Exception: desc = None
            if desc and len(desc) == n: break
        info["n_desc"] = len(desc) if desc else 0
        if not desc: return None, info
        dtxt = "\n".join(f"Frame {k+1}: {s}" for k, s in enumerate(desc))
        prog = None
        for attempt in range(2):
            raw = self.q.generate([{"type": "text", "text": DA_ASSESS.format(task=instr, description=dtxt)}], max_new_tokens=900, do_sample=attempt > 0, temperature=0.3)
            a = _json_list(raw)
            try: p = [float(x) for x in a[0]["progress"]]
            except Exception: p = None
            if p:
                info["n_prog"] = len(p); info["completion_state"] = a[0].get("completion state", "")[:300]
                prog = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(p)), p) if len(p) != n else np.array(p)
                break
        return (None if prog is None else prog.tolist()), info
    def run_batch(self, items):
        """items: list of (frames, sel, instr) with equal len(sel); greedy batched version of run(); falls back to run() on any parse problem"""
        n = len(items[0][1]); ims = [self.imgs(f, s) for f, s, _ in items]; res = [None] * len(items)
        g = self.q.generate_batch([im + [{"type": "text", "text": DA_GROUND.format(task=it[2])}] for im, it in zip(ims, items)], max_new_tokens=300)
        objs = []
        for x in g:
            j = _json_list(x)
            try: objs.append(", ".join(j[0]["all_objects"]))
            except Exception: objs.append("")
        d = self.q.generate_batch([im + [{"type": "text", "text": DA_DESC.format(objects=o, N=n)}] for im, o in zip(ims, objs)], max_new_tokens=n * 70 + 200)
        descs = []
        for x in d:
            j = _json_list(x)
            try: ds = j[0]["descriptions"]
            except Exception: ds = None
            descs.append(ds if ds and len(ds) == n else None)
        ok = [i for i, ds in enumerate(descs) if ds]
        if ok:
            a = self.q.generate_batch([[{"type": "text", "text": DA_ASSESS.format(task=items[i][2], description="\n".join(f"Frame {k+1}: {s}" for k, s in enumerate(descs[i])))}] for i in ok], max_new_tokens=900)
            for i, x in zip(ok, a):
                j = _json_list(x)
                try: p = [float(v) for v in j[0]["progress"]]
                except Exception: p = None
                if p and len(p) == n: res[i] = (p, dict(objects=objs[i], n_desc=n, n_prog=n, completion_state=j[0].get("completion state", "")[:300], batched=True))
        for i in range(len(items)):
            if res[i] is None:   # fallback: original sequential pipeline with retries
                f, s, ins = items[i]; p, info = self.run(f, s, ins); info["fallback"] = True; res[i] = (p, info)
        return res
    def score(self, frames, idx, instr, kind):
        T = len(frames); n = self.NF_CHUNK if kind == "chunk" else self.NF
        sel = uniform_idx(T, n); prog, info = self.run(frames, sel, instr)
        if prog is None: return (dict(comps=dict(final=float("nan")), invalid=True, info=info) if kind != "chunk" else dict(steps=[], prog=[], invalid=True, info=info))
        if kind == "chunk": return dict(steps=[s + 1 for s in sel], prog=prog, info=info)
        return dict(comps=dict(final=float(prog[-1]), last2=float(np.mean(prog[-2:]))), prog=prog, info=info)

# ---------------- 3. Robometer (venv: robometer_env) ----------------
class Robometer:
    def __init__(self, model_id, nf=16):
        import torch
        self.nf = nf
        from robometer.utils.save import load_model_from_hf
        from robometer.utils.setup_utils import setup_batch_collator
        self.dev = torch.device("cuda"); self.ngpu = 1
        self.cfg, self.tokenizer, self.processor, self.model = load_model_from_hf(model_path=model_id, device=self.dev)
        self.model.eval(); self.collator = setup_batch_collator(self.processor, self.tokenizer, self.cfg, is_eval=True)
        lc = getattr(self.cfg, "loss", None)
        self.discrete = getattr(lc, "progress_loss_type", "l2").lower() == "discrete" if lc else False
        self.bins = getattr(lc, "progress_discrete_bins", None) or getattr(self.cfg.model, "progress_discrete_bins", 10)
        self.max_frames = getattr(self.cfg.data, "max_frames", 8)
    def run(self, frames, sel, instr):
        from robometer.data.dataset_types import ProgressSample, Trajectory
        from robometer.evals.eval_server import compute_batch_outputs
        arr = np.stack([np.asarray(frames[i]) for i in sel]).astype(np.uint8)
        traj = Trajectory(frames=arr, frames_shape=tuple(arr.shape), task=instr, id="0", metadata={"subsequence_length": len(sel)}, video_embeddings=None)
        batch = self.collator([ProgressSample(trajectory=traj, sample_type="progress")]); pi = batch["progress_inputs"]
        for k, v in pi.items():
            if hasattr(v, "to"): pi[k] = v.to(self.dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            r = compute_batch_outputs(self.model, self.tokenizer, pi, sample_type="progress", is_discrete_mode=self.discrete, num_bins=self.bins)
        prog = np.array(r["progress_pred"][0], float); sp = r.get("outputs_success", {}).get("success_probs", [[]])
        return prog, np.array(sp[0], float)
    def score(self, frames, idx, instr, kind):
        T = len(frames); sel = uniform_idx(T, self.nf); prog, sp = self.run(frames, sel, instr)
        if kind == "chunk": return dict(steps=[s + 1 for s in sel[:len(prog)]], prog=prog.tolist(), succ=sp.tolist())
        return dict(comps=dict(prog_last=float(prog[-1]), succ_last=float(sp[-1]) if len(sp) else float("nan"), succ_max=float(sp.max()) if len(sp) else float("nan")), prog=prog.tolist(), succ=sp.tolist(), n_in=len(sel))

REG = {
 "topreward_8b":  lambda: TopReward("Qwen/Qwen3-VL-8B-Instruct"),
 "topreward_32b": lambda: TopReward("Qwen/Qwen3-VL-32B-Instruct"),
 "gvl_8b":        lambda: GVL("Qwen/Qwen3-VL-8B-Instruct"),
 "da_8b":         lambda: DA("Qwen/Qwen3-VL-8B-Instruct"),
 "yesno_8b":      lambda: YesNo("Qwen/Qwen3-VL-8B-Instruct"),
 "roboreward_8b": lambda: RoboReward("teetone/RoboReward-8B"),
 "roboreward_4b": lambda: RoboReward("teetone/RoboReward-4B"),
 "robometer_4b":  lambda: Robometer("robometer/Robometer-4B"),
 "robometer_4b_libero": lambda: Robometer("aliangdw/Robometer-4B-LIBERO"),
 "robometer_4b_8f": lambda: Robometer("robometer/Robometer-4B", nf=8),
 "robometer_4b_libero_8f": lambda: Robometer("aliangdw/Robometer-4B-LIBERO", nf=8),
}
