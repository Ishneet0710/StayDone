"""Can a detailed view of the latest frame tell a held goal from an undone one? Known tasks only, one model per task.

extract: DINOv2 patch features (8 x 8 grid, both cameras) at every held stop. Needs a GPU, torch and transformers.
compare: the same classifier on these features and on the frozen Robometer features, five folds by scene reset.
This looks for missing information. It says nothing about unseen tasks.
"""
import argparse
import json
from pathlib import Path

import numpy as np

TASKS = ("libero_goal/05", "libero_goal/09", "libero_10/05", "libero_10/06", "libero_10/09", "libero_object/05",
         "libero_object/09", "libero_spatial/08")


def task_of(path):
    parts = path.stem.split("_")
    return f"{parts[0]}_{parts[1]}/{parts[2]}"


def extract(args):
    import cv2
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(args.model, dtype=torch.float16).cuda().eval()
    mean, std = (torch.tensor(v).view(1, 3, 1, 1).cuda() for v in ([.485, .456, .406], [.229, .224, .225]))
    args.output.mkdir(parents=True, exist_ok=True)
    for path in sorted(p for root in args.input for p in root.glob("libero_*.npz") if task_of(p) in TASKS):
        target = args.output / path.name
        if target.exists():
            continue
        images = []
        with np.load(path, allow_pickle=False) as data:
            rows = np.searchsorted(data["frame_steps"], data["hold_steps"])
            if not np.array_equal(data["frame_steps"][rows], data["hold_steps"]):
                raise ValueError(f"No frame at a held stop in {path}")
            for camera in ("", "wrist_"):
                jpeg, at = data[f"{camera}jpeg"], data[f"{camera}jpeg_offsets"]
                images += [cv2.imdecode(jpeg[at[i]:at[i + 1]], cv2.IMREAD_COLOR)[:, :, ::-1] for i in rows]
        x = torch.from_numpy(np.stack(images)).cuda().permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, size=(448, 448), mode="bicubic", antialias=True).clamp(0, 1)
        with torch.inference_mode():
            tokens = model(((x - mean) / std).half()).last_hidden_state[:, 1:]
        n, count, dim = tokens.shape
        side = int(count ** .5)
        grid = torch.nn.functional.adaptive_avg_pool2d(tokens.float().transpose(1, 2).reshape(n, dim, side, side), 8)
        grid = torch.nn.functional.normalize(grid, dim=1).reshape(2, n // 2, -1).permute(1, 0, 2).reshape(n // 2, -1)
        with target.with_suffix(".part").open("wb") as f:
            np.savez(f, x=grid.half().cpu().numpy())
        target.with_suffix(".part").replace(target)


def predictions(x, y, group, weight, dims=300):
    """Out-of-fold scores. Principal directions and the classifier are fitted on the training resets only."""
    from sklearn.linear_model import LogisticRegression

    out = np.zeros(len(x))
    for f in np.unique(group):
        train = group != f
        if len(np.unique(y[train])) < 2:
            out[~train] = y[train][0]
            continue
        center = x[train].mean(0)
        a, b = x[train] - center, x[~train] - center
        value, vector = np.linalg.eigh(a @ a.T)
        keep = np.argsort(value)[::-1][:dims]
        keep = keep[value[keep] > value.max() * 1e-6]
        basis = vector[:, keep] / np.sqrt(value[keep])
        scale = np.sqrt(value[keep][0] / len(a))
        p, q = (a @ a.T) @ basis / scale, (b @ a.T) @ basis / scale
        out[~train] = LogisticRegression(C=1.0, max_iter=3000).fit(p, y[train], sample_weight=weight[train]).predict_proba(q)[:, 1]
    return out


def compare(args):
    from unseen_families import first_pass, outcome, ranking, tune

    labels, robometer = {}, {}
    for l, s in zip(args.labels, args.scores):
        for name, r in json.loads(l.read_text()).items():
            if r["task"] in TASKS:
                labels[name] = r
                with np.load(s / f"{name}.npz", allow_pickle=False) as d:
                    x = d["features"].astype(np.float32)
                    robometer[name] = x / np.linalg.norm(x, axis=1, keepdims=True)
    report = {}
    for task in TASKS:
        names = sorted(n for n, r in labels.items() if r["task"] == task)
        natural = np.array(["switch_task" not in labels[n] for n in names])
        fold = np.array([int(n.split("_")[3]) % 5 for n in names])
        held = np.stack([labels[n]["held"] for n in names]).astype(bool)
        closer = []
        for n in names:
            with np.load(args.features / f"{n}.npz", allow_pickle=False) as d:
                closer.append(d["x"].astype(np.float32))
        views = {"robometer": np.stack([robometer[n] for n in names]), "closer_look": np.stack(closer)}
        h, g = held[natural], fold[natural]
        timer = np.zeros(len(h), int)
        for f in range(5):
            timer[g == f] = h[g != f].mean(0).argmax()
        report[task] = dict(timer=float(outcome(h, timer).mean()), perfect=float(h.any(1).mean()))
        for view, x in views.items():
            flat = lambda m: predictions(x[m].reshape(-1, x.shape[-1]), held[m].reshape(-1), np.repeat(fold[m], held.shape[1]),
                                         np.ones(m.sum() * held.shape[1])).reshape(-1, held.shape[1])
            score = flat(np.ones(len(names), bool))[natural]
            choice = np.zeros(len(h), int)
            for f in range(5):  # The threshold for a fold comes from models that never saw that fold.
                rest = fold != f
                inner = flat(rest)[natural[rest]]
                choice[g == f] = first_pass(score[g == f], tune(inner, h[g != f], np.full((g != f).sum(), task)))
            report[task][view] = dict(success=float(outcome(h, choice).mean()), mean_check=float(choice.mean() + 1),
                                      ranks_held_above=ranking(score, h))
        print(task, json.dumps(report[task]), flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--input", type=Path, nargs="+", required=True)
    e.add_argument("--output", type=Path, required=True)
    e.add_argument("--model", default="facebook/dinov2-large")
    c = sub.add_parser("compare")
    c.add_argument("--labels", type=Path, nargs="+", required=True)
    c.add_argument("--scores", type=Path, nargs="+", required=True)
    c.add_argument("--features", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extract(args) if args.command == "extract" else compare(args)
