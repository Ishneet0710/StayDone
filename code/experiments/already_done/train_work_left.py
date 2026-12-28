"""Trains a vision-language model to say from one picture whether a task is finished. Tests which pictures it should see.

Pictures come from collect_arm_or_scene.py, six from each run, three finished and three not:
  ordinary  what plain rollouts contain: three moments of the policy's attempt, and three with the arm where it finished
  shuffled  the same scenes with the arm in different places: finished with the arm at the end, halfway and home;
            unfinished with the arm at its first pose, on the way, and where it will finish
  all       every picture of both, to train the check that collect_checked.py uses
The first two have the same number of pictures. LIBERO-Goal tasks share one scene, so its finished scenes are also used with the
instruction of another task ("other_task"), for which they are not finished. With --before the model also gets the picture
from before the robot started. Noticing that something changed is then not enough. Task families (unseen_families.py) are split into four groups. Each group is
tested with a model trained on the other three. --mode none scores the untrained model. One process does one group.
"""
import argparse
import io
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer_followup" / "pilot"))
from unseen_families import FAMILY  # noqa: E402
from summarize_arm_or_scene import usable  # noqa: E402

GROUPS = [["bowl on plate"], ["in the basket"], ["drawer", "stove on, moka pot", "on top of cabinet", "mug on plate"],
          ["bowl on stove", "push plate", "cheese in bowl", "bottle on rack", "book in caddy", "mug in microwave"]]
PLACES = ("done_end", "done_lift", "done_half", "done_home", "undone_end", "undone_home", "undone_way", "other_task")
QUESTION = ('The robot was given this task: "{}". Look only at the objects, not at where the robot arm is. '
            "Is the task already finished? Answer yes or no.")
BEFORE = "The first picture was taken before the robot started, the second one now. "


def picture(d, option, step):
    """The saved picture closest to a step, with the goal at that step."""
    steps, at = d[f"{option}_frame_steps"], d[f"{option}_jpeg_offsets"]
    i = int(np.abs(steps - step).argmin())
    return d[f"{option}_jpeg"][at[i]:at[i + 1]].tobytes(), bool(d[f"{option}_goal"][steps[i]])


def load(folders):
    rows = []
    for path in sorted(p for f in folders for p in f.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            m = json.loads(str(d["metadata"]))
            if not usable(m):
                continue
            n = len(d["first_goal"]) - 1
            pictures = {p: picture(d, p, 0) for p in PLACES if p in m["options"]}
            pictures["undone_way"] = picture(d, "first", 0.5 * n)
            pictures.update({f"ordinary_{i}": picture(d, "first", f * n) for i, f in enumerate((0, 0.35, 0.7))})
            pictures.update({f"ordinary_{3 + i}": picture(d, "done_end", s) for i, s in enumerate((0, 40, 80))})
            before = picture(d, "undone_home", 0)[0]
            for name, (image, done) in pictures.items():
                rows.append(dict(run=path.stem, task=m["task"], asked=m["task"], instruction=m["instruction"], place=name, image=image,
                                 before=before, done=done))
    words = {r["task"]: r["instruction"] for r in rows}
    goal = sorted(t for t in words if t.startswith("libero_goal/"))
    for i, r in enumerate([r for r in rows if r["place"] == "done_home" and r["task"] in goal]):
        asked = [t for t in goal if t != r["task"]][i % (len(goal) - 1)]
        rows.append({**r, "asked": asked, "instruction": words[asked], "place": "other_task", "done": False})
    return rows


def chosen(rows, mode):
    if mode == "all":
        return rows
    if mode == "ordinary":
        return [r for r in rows if r["place"].startswith("ordinary_") or r["place"] == "other_task"]
    wanted = ("other_task", "done_end", "done_half", "done_home", "undone_end", "undone_home", "undone_way")
    return [r for r in rows if r["place"] in wanted]


class Model:
    def __init__(self, checkpoint, lora, before):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.before = before
        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.processor.tokenizer.padding_side = "left"
        self.net = Qwen3VLForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.bfloat16).to("cuda")
        if lora:
            from peft import LoraConfig, get_peft_model

            self.net = get_peft_model(self.net, LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0.05, target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)"))
        token = self.processor.tokenizer.convert_tokens_to_ids
        self.yes, self.no = token(["Yes", "yes"]), token(["No", "no"])

    def __call__(self, rows):
        """Log odds that the task is finished."""
        texts, images = [], []
        for r in rows:
            shown = ["before", "image"] if self.before else ["image"]
            text = (BEFORE if self.before else "") + QUESTION.format(r["instruction"])
            message = [dict(role="user", content=[dict(type="image") for _ in shown] + [dict(type="text", text=text)])]
            texts.append(self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True))
            images += [Image.open(io.BytesIO(r[k])).convert("RGB").resize((448, 448), Image.BICUBIC) for k in shown]
        batch = self.processor(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")
        logits = self.net(**batch, logits_to_keep=1).logits[:, -1].float()
        return logits[:, self.yes].logsumexp(1) - logits[:, self.no].logsumexp(1)


def train(model, rows, epochs, size, rate, seed):
    rng = random.Random(seed)
    params = [p for p in model.net.parameters() if p.requires_grad]
    steps = epochs * (len(rows) // size)
    optimizer = torch.optim.AdamW(params, lr=rate, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=steps, pct_start=0.1)
    model.net.train()
    done = 0
    for _ in range(epochs):
        order = rng.sample(rows, len(rows))
        for i in range(0, len(rows) // size * size, size):
            batch = order[i:i + size]
            target = torch.tensor([float(r["done"]) for r in batch], device="cuda")
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(batch), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            done += 1
            if done % 20 == 0 or done == steps:
                print(f"step {done}/{steps} loss {loss.item():.3f}", flush=True)
    model.net.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--mode", choices=("none", "ordinary", "shuffled", "all"), required=True)
    p.add_argument("--group", type=int, choices=range(len(GROUPS)), required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--rate", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--before", action="store_true", help="Also show the picture from before the robot started")
    p.add_argument("--save", action="store_true", help="Keep the trained weights")
    p.add_argument("--limit", type=int, help="Use only this many pictures, for a check")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    rows = load(args.input)
    test = [r for r in rows if FAMILY[r["task"]] in GROUPS[args.group] and r["place"] in PLACES]
    learn = chosen([r for r in rows if not {FAMILY[r["task"]], FAMILY[r["asked"]]} & set(GROUPS[args.group])], args.mode)
    if args.limit:
        rng = random.Random(0)
        test, learn = rng.sample(test, min(len(test), args.limit)), rng.sample(learn, min(len(learn), args.limit))
    print(f"{args.mode} group {args.group}: {len(learn)} training pictures ({np.mean([r['done'] for r in learn]):.2f} finished), "
          f"{len(test)} test pictures", flush=True)
    model = Model(args.checkpoint, args.mode != "none", args.before)
    if args.mode != "none":
        train(model, learn, args.epochs, args.batch, args.rate, args.seed)
    scores = []
    with torch.inference_mode():
        for i in range(0, len(test), 32):
            scores += model(test[i:i + 32]).cpu().tolist()
    args.output.mkdir(parents=True, exist_ok=True)
    out = [dict(run=r["run"], task=r["task"], place=r["place"], done=r["done"], score=s) for r, s in zip(test, scores, strict=True)]
    if args.save:
        model.net.save_pretrained(args.output / f"{args.mode}-{args.group}-{args.seed}")
    (args.output / f"{args.mode}-{args.group}-{args.seed}.json").write_text(json.dumps(out) + "\n")
    print(f"correct {np.mean([(r['score'] > 0) == r['done'] for r in out]):.3f}")


if __name__ == "__main__":
    main()
