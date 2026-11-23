"""Convert kept pi0.5 rollouts (data/rollouts/<run>/ep/*.npz) into a LeRobot dataset for openpi LoRA training.

  source third_party/pi05_env.sh; source third_party/openpi/.venv/bin/activate
  HF_LEROBOT_HOME=/mnt/nas/ishneet/qplan/data/lerobot python pi05_to_lerobot.py --run pi05_fixedH --keep <filters/robometer_4b.json> --name qplan/pi05_robometer

Same schema as openpi examples/libero/convert_libero_data_to_lerobot.py (image, wrist_image, state, actions, task), except that
`actions` holds the 10-step chunk actions[t:t+10] per row (edge-padded at the episode end, as LeRobot's delta_timestamps does),
because rows are recorded every 2nd env step; the train config uses action_sequence_keys=() so openpi uses the stored chunk as is.
"""
import argparse, json, os, shutil
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="pi05_fixedH")
ap.add_argument("--keep", required=True, help="json {episode key: true} (filters/*.json)")
ap.add_argument("--name", required=True)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--H", type=int, default=10)
args = ap.parse_args()
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

keep = sorted(json.loads(Path(args.keep).read_text()))
if args.limit:
    keep = keep[: args.limit]
out = HF_LEROBOT_HOME / args.name
if out.exists():
    shutil.rmtree(out)
ds = LeRobotDataset.create(
    repo_id=args.name, robot_type="panda", fps=10,
    features={"image": {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
              "wrist_image": {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
              "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
              "actions": {"dtype": "float32", "shape": (args.H, 7), "names": ["chunk", "actions"]}},
    image_writer_threads=8, image_writer_processes=4)
root = Path("/mnt/nas/ishneet/qplan/data")
rows = 0
for n, key in enumerate(keep):
    d = np.load(root / key)
    tt, A, S = d["tt"], d["actions"], d["state"]; instr = str(d["instruction"]); IMG, WR = d["img"], d["wrist"]   # load once (NpzFile re-decompresses on every access)
    Apad = np.concatenate([A, np.repeat(A[-1:], args.H, 0)], 0)
    for j, t in enumerate(tt):
        ds.add_frame({"image": IMG[j], "wrist_image": WR[j], "state": S[t], "actions": Apad[t:t + args.H],
                      "task": instr})
        rows += 1
    ds.save_episode()
    if n % 25 == 0:
        print(f"{n+1}/{len(keep)} episodes, {rows} rows", flush=True)
print(f"done: {len(keep)} episodes, {rows} rows -> {out}")
Path(out / ".qplan_done").write_text("ok")
