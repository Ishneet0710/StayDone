"""Turn RoboEval runs (rollout_rho.py or rollout_v2.py with FRAME_JPEG) into model inputs at a fixed set of checks.

labels: whether the goal is true at each check. Needs no GPU.
score:  frozen Robometer score and features from eight head-camera frames up to each check. Needs a GPU.
look:   DINOv2 patch features (8 x 8 grid, three cameras) of the frame at each check, projected at random from 1,024 to
        128 numbers per place to save disk. Needs a GPU.

A check is every 10 steps for limits up to 300, every 20 for 400 and every 40 for 800, up to 1.5 times the limit. Runs
that the simulator ended early have fewer checks. Labels are kept apart from the model inputs.
"""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

CAMERAS = ("head", "left_wrist", "right_wrist")
# Name in the challenge, the challenge's time limit, and the benchmark's own text for the task. Rho gets 250 steps everywhere.
TASKS = {
    "lift_pot": ("LiftPot", 200, "Grip the kitchen pot by its handles and raise it above the table."),
    "lift_tray": ("LiftTray", 200, "Grasp the breakfast tray with the two grippers and lift it clear of the source table."),
    "pack_box": ("PackBox", 400, "Have each arm interact with the two-flap packing box and close both flaps until the "
                 "opening is fully covered."),
    "pick_single_book_from_table": ("PickSingleBookFromTable", 300, "Grip the target book on the table and lift it up."),
    "rotate_valve": ("RotateValve", 400, "Rotate each valve counterclockwise."),
    "stack_single_book_shelf": ("StackSingleBookShelf", 800, "Pick up the book from the table and place it in contact with "
                                "one of the shelves."),
    "stack_two_blocks": ("StackTwoBlocks", 400, "Manipulate two cubes placed on the table so that they are stacked."),
    "cube_handover": ("CubeHandover", 400, "Pass a cube between the robot's two arms."),
}
RHO_LIMIT = 250


def describe(stem):
    """Policy, task, seed, attempt and time limit from a file name such as lift_pot_5000000_r0 or LiftPot_3000000_r0."""
    task, seed, attempt = re.fullmatch(r"(.+)_(\d+)_r(\d+)", stem).groups()
    if task in TASKS:
        return dict(policy="rho", task=task, seed=int(seed), attempt=int(attempt), limit=RHO_LIMIT)
    name, limit = next((k, v[1]) for k, v in TASKS.items() if v[0] == task)
    return dict(policy="winner", task=name, seed=int(seed), attempt=int(attempt), limit=limit)


def checks(limit, length):
    stride = 10 if limit <= 300 else 20 if limit <= 400 else 40
    return np.arange(stride, min(int(1.5 * limit), length) + 1, stride)


def history(times, stop):
    """Eight saved frames spread over the run so far, ending at the check."""
    past = np.flatnonzero(times <= stop)
    if not len(past) or times[past[-1]] != stop:
        raise ValueError(f"No frame at step {stop}")
    return past[np.rint(np.linspace(0, len(past) - 1, 8)).astype(int)]


def frames(data, camera, rows):
    import cv2

    out = {}
    for i in np.unique(rows):
        image = cv2.imdecode(data[camera][i, :data[f"{camera}_len"][i]], cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable {camera} frame {i}")
        out[i] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return np.stack([out[i] for i in rows])


def runs(root):
    for path in sorted((root / "frames").glob("*.npz")):
        info = describe(path.stem)
        with np.load(path, allow_pickle=False) as data:
            data = {k: data[k] for k in data.files}
        yield path, info, data, checks(info["limit"], len(data["succ"]))


def labels(args):
    out = {path.stem: dict(info, steps=steps.tolist(), now=data["succ"][steps - 1].astype(bool).tolist(), length=len(data["succ"]))
           for path, info, data, steps in runs(args.input)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out) + "\n")
    print(f"{len(out)} runs, {sum(len(r['steps']) for r in out.values())} checks")


def mine(args):
    """This worker's runs that are not done yet, each with a function that saves its result in one step."""
    args.output.mkdir(parents=True, exist_ok=True)
    for i, (path, info, data, steps) in enumerate(runs(args.input)):
        target = args.output / path.name
        if i % args.workers == args.worker and not target.exists():
            def save(**arrays):
                part = target.with_suffix(".part")
                with part.open("wb") as f:
                    np.savez(f, steps=steps, **arrays)
                part.replace(target)
            yield path, info, data, steps, save


def score(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer_followup/pilot"))
    from score import Scorer

    scorer = Scorer(args.model)
    for path, info, data, steps, save in mine(args):
        rows = np.stack([history(data["t"], s) for s in steps])
        clips = frames(data, "head", rows.ravel())
        clips = clips.reshape(*rows.shape, *clips.shape[1:])
        out = [scorer(c, TASKS[info["task"]][2], f"{path.stem}:{s}") for c, s in zip(clips, steps)]
        save(judge=np.array([o[0] for o in out], np.float32), features=np.stack([o[1] for o in out]).astype(np.float16))


def look(args):
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(args.model, dtype=torch.float16).cuda().eval()
    mean, std = (torch.tensor(v).view(1, 3, 1, 1).cuda() for v in ([.485, .456, .406], [.229, .224, .225]))
    project = torch.randn(model.config.hidden_size, 128, generator=torch.Generator().manual_seed(0)).cuda() / 128 ** .5
    for path, info, data, steps, save in mine(args):
        rows = np.array([history(data["t"], s)[-1] for s in steps])
        x = torch.from_numpy(np.concatenate([frames(data, c, rows) for c in CAMERAS])).cuda().permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, size=(448, 448), mode="bicubic", antialias=True).clamp(0, 1)
        with torch.inference_mode():
            tokens = torch.cat([model(((b - mean) / std).half()).last_hidden_state[:, 1:] for b in x.split(64)])
        n, count, dim = tokens.shape
        side = int(count ** .5)
        grid = torch.nn.functional.adaptive_avg_pool2d(tokens.float().transpose(1, 2).reshape(n, dim, side, side), 8)
        grid = torch.nn.functional.normalize(grid, dim=1).flatten(2).transpose(1, 2) @ project
        save(x=grid.reshape(len(CAMERAS), len(steps), 64, 128).transpose(0, 1).half().cpu().numpy())  # checks, cameras, places, 128


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("labels", "score", "look"))
    parser.add_argument("--input", type=Path, required=True, help="A run folder with frames/")
    parser.add_argument("--output", type=Path, required=True, help="labels.json, or a folder")
    parser.add_argument("--model", help="Robometer folder for score")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.model = args.model or "facebook/dinov2-large"
    {"labels": labels, "score": score, "look": look}[args.command](args)
