"""LoRA fine-tuning of Robometer-4B's success output on one label objective, then prediction.

Both objectives use the same: base checkpoint, clips (8-frame RGB prefix + instruction, exactly as scored
by pilot/score.py), nested data budget (first N of one fixed task-balanced order), sample order, number of
updates, LoRA config (Robometer's own PEFTConfig defaults: r=32, alpha=64, dropout 0.05, q/k/v/o/gate/up/down
projections of the language model; vision encoder frozen) and optimiser. Only the label differs:
  goal_now        -> y (simulator predicate at the checkpoint)
  goal_after_hold -> hold_success[step] (predicate after the 100-step hold)
Trainable: LoRA adapters + success_head. Loss: BCE on the success logit of the last frame.

Usage:
  lora_train.py --objective goal_after_hold --budget 1000 --out DIR --sources hold_dense_raw roboeval_dense_raw
                [--epochs 3] [--max-updates N] [--predict-splits calibration test target --predict-dirs ...]
"""
import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

B = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(B / "pilot"))
from score import decode_clip  # noqa: E402
from robometer.data.dataset_types import ProgressSample, Trajectory  # noqa: E402
from robometer.utils.save import load_model_from_hf  # noqa: E402
from robometer.utils.setup_utils import setup_batch_collator  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--objective", choices=["goal_now", "goal_after_hold"], required=True)
p.add_argument("--budget", type=int, required=True, help="number of distinct training clips")
p.add_argument("--out", type=Path, required=True)
p.add_argument("--sources", nargs="+", required=True, help="raw rollout dirs (LIBERO jpeg format or clip format)")
p.add_argument("--checkpoint", default=str(B / "hf" / "robometer-native"))
p.add_argument("--epochs", type=float, default=3.0)
p.add_argument("--accum", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--max-updates", type=int, default=None, help="smoke: stop after this many optimizer updates")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--load-adapter", type=Path, default=None, help="skip training; load adapter_and_head.pt and only predict")
p.add_argument("--predict-dirs", nargs="*", default=[])
p.add_argument("--predict-splits", nargs="*", default=["calibration", "test", "target"])
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=True)


def checkpoints(path):
    """Yield (record, clip) for every hold checkpoint of a rollout file, in either format."""
    with np.load(path, allow_pickle=False) as data:
        if "records" in data.files:
            for record, clip in zip(json.loads(str(data["records"])), data["clips"]):
                yield record, np.ascontiguousarray(clip)
        else:
            meta = json.loads(str(data["metadata"]))
            trace, steps = data["trace"], data["frame_steps"]
            for step in sorted(meta["hold_success"], key=int):
                s = int(step)
                record = dict(meta, step=s, y=int(trace[s - 1]),
                              hold_success={k: int(v) for k, v in meta["hold_success"].items()})
                yield record, decode_clip(data, steps, s)


def index(dirs, splits):
    items = []
    for d in dirs:
        for path in sorted(Path(d).glob("*.npz")):
            with np.load(path, allow_pickle=False) as data:
                if "records" in data.files:
                    recs = json.loads(str(data["records"]))
                    split, task = recs[0]["split"], (recs[0]["suite"], recs[0]["task_id"])
                    steps = [r["step"] for r in recs]
                else:
                    meta = json.loads(str(data["metadata"]))
                    split, task = meta["split"], (meta["suite"], meta["task_id"])
                    steps = sorted(int(s) for s in meta["hold_success"])
            if split in splits:
                items += [(str(path), s, task) for s in steps]
    return items


# Fixed, objective-independent, task-balanced order: shuffle within each task, then round-robin over tasks.
train_items = index(args.sources, {"train"})
by_task = defaultdict(list)
for item in train_items:
    by_task[item[2]].append(item)
rng = random.Random(1234)
queues = []
for task in sorted(by_task):
    q = by_task[task][:]
    rng.shuffle(q)
    queues.append(q)
order = []
while any(queues):
    for q in queues:
        if q:
            order.append(q.pop())
if args.budget > len(order):
    raise SystemExit(f"budget {args.budget} > available training clips {len(order)}")
subset = order[:args.budget]
manifest = dict(objective=args.objective, budget=args.budget, n_available=len(order),
                tasks=sorted({json.dumps(i[2]) for i in subset}), clips=[[i[0], i[1]] for i in subset])
(args.out / "data_manifest.json").write_text(json.dumps(manifest))

# Load the clips (cache by file) and labels.
cache, data = {}, []
for path, step, _ in subset:
    if path not in cache:
        cache[path] = {r["step"]: (r, c) for r, c in checkpoints(path)}
    record, clip = cache[path][step]
    label = record["y"] if args.objective == "goal_now" else int(record["hold_success"][str(step)])
    data.append((clip, record["instruction"], int(label)))
cache.clear()
print(f"{len(data)} clips, positives {sum(d[2] for d in data)}", flush=True)

torch.manual_seed(args.seed)
device = torch.device("cuda")
exp, tokenizer, processor, model = load_model_from_hf(args.checkpoint, device)
collate = setup_batch_collator(processor, tokenizer, exp, is_eval=True)
from peft import LoraConfig, get_peft_model  # noqa: E402
model.model = get_peft_model(model.model, LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
for name, param in model.named_parameters():
    param.requires_grad = ("lora_" in name) or name.startswith("success_head")
trainable = [prm for prm in model.parameters() if prm.requires_grad]
print("trainable params", sum(prm.numel() for prm in trainable), flush=True)
opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)


def success_logit(clip, instruction, ident):
    traj = Trajectory(frames=clip, frames_shape=tuple(clip.shape), task=instruction, id=ident,
                      metadata={"subsequence_length": len(clip)}, video_embeddings=None)
    inputs = collate([ProgressSample(trajectory=traj, sample_type="progress")])["progress_inputs"]
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out, _ = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                       pixel_values=inputs.get("pixel_values"), pixel_values_videos=inputs.get("pixel_values_videos"),
                       image_grid_thw=inputs.get("image_grid_thw"), video_grid_thw=inputs.get("video_grid_thw"),
                       second_per_grid_ts=inputs.get("second_per_grid_ts"), sample_type="progress", timing_raw=None)
    return out.success_logits["A"].reshape(-1)[-1].float()


# Same sample order for both objectives (depends only on budget and seed).
total_updates = int(np.ceil(args.epochs * len(data) / args.accum))
if args.max_updates:
    total_updates = min(total_updates, args.max_updates)
order_rng = np.random.default_rng(args.seed)
stream = []
while len(stream) < total_updates * args.accum:
    stream += order_rng.permutation(len(data)).tolist()
stream = stream[:total_updates * args.accum]
if args.load_adapter:
    state = torch.load(args.load_adapter, map_location="cpu")
    names = {n for n, _ in model.named_parameters()}
    missing = [n for n in state if n not in names]
    if missing or len(state) != len(trainable):
        raise SystemExit(f"adapter mismatch: {len(missing)} unknown names, {len(state)} saved vs {len(trainable)} trainable")
    model.load_state_dict(state, strict=False)
    total_updates = 0
    print(f"loaded {len(state)} tensors from {args.load_adapter}", flush=True)
model.train()
log = open(args.out / "train_log.jsonl", "w")
t0 = time.time()
for update in range(total_updates):
    opt.zero_grad(set_to_none=True)
    losses = []
    for k in stream[update * args.accum:(update + 1) * args.accum]:
        clip, instruction, label = data[k]
        logit = success_logit(clip, instruction, f"train:{k}")
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, torch.tensor(float(label), device=device))
        (loss / args.accum).backward()
        losses.append(loss.item())
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    opt.step()
    rec = dict(update=update + 1, loss=float(np.mean(losses)), seconds=round(time.time() - t0, 1),
               max_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
    log.write(json.dumps(rec) + "\n")
    log.flush()
    if (update + 1) % 10 == 0 or update == 0:
        print(rec, flush=True)
if not args.load_adapter:
    torch.save({n: prm.detach().cpu() for n, prm in model.named_parameters() if prm.requires_grad}, args.out / "adapter_and_head.pt")
(args.out / "train_summary.json").write_text(json.dumps(dict(
    updates=total_updates, accum=args.accum, lr=args.lr, epochs=args.epochs, seconds=round(time.time() - t0, 1),
    max_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name())))

# Predict on calibration/test/target checkpoints; rows match the frozen-feature format (baseline = LoRA prob).
model.eval()
pred_dir = args.out / "predictions"
pred_dir.mkdir(exist_ok=True)
with torch.inference_mode():
    for d in args.predict_dirs:
        for path in sorted(Path(d).glob("*.npz")):
            rows = []
            for record, clip in checkpoints(path):
                if record["split"] not in args.predict_splits:
                    break
                prob = torch.sigmoid(success_logit(clip, record["instruction"], f"{path.stem}:{record['step']}")).item()
                rows.append(dict({k: v for k, v in record.items()
                                  if k in ("suite", "task_id", "attempt", "split", "step", "y", "hold_success", "instruction")},
                                 lora=prob))
            if rows:
                (pred_dir / f"{Path(d).name}__{path.stem}.json").write_text(json.dumps(rows))
print("done", flush=True)
