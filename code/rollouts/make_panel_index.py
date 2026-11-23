"""Index the fresh fixed-horizon rollouts for the reward-panel scorer and write the oracle labels.

For each trial k: data/rollouts/fresh_fixedH/panel/trial{k}/{episode_log.jsonl, videos/ (symlinks)} in the layout
reward_panel/code/common.py expects (RP_BASE). One directory per trial because the panel keys episodes by instance id.
The panel's `success` field = success_at_end (only used by its analysis, never by scoring); env_steps = 700 for all.
Oracle labels (never used by label-free rows): data/rollouts/fresh_fixedH/oracle_labels.json
"""
import json, os, re, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qplan.episodes import DATA_ROOT, list_episodes, load_episode

RUN = DATA_ROOT / "rollouts" / (sys.argv[1] if len(sys.argv) > 1 else "fresh_fixedH")
split = json.loads((DATA_ROOT / "splits/liberoplus_split.json").read_text())
base = {r["task_id"]: r["base"] for r in split["train"] + split["heldout"]}
vids = {}
for f in os.listdir(RUN / "videos"):
    m = re.search(r"task(\d+)_trial(\d+)--success=(True|False)", f)
    vids[(int(m[1]), int(m[2]))] = f
labels, per_trial = {}, {}
for p in list_episodes(RUN):
    a, m = load_episode(p, images=False)
    key = str(p.relative_to(DATA_ROOT))
    if (m["task_id"], m["trial"]) not in vids:
        continue      # video not written yet (episode still finishing) -> picked up on the next pass
    labels[key] = dict(task_id=m["task_id"], trial=m["trial"], base=base[m["task_id"]], T=m["T"],
                       success_at_end=m["success_at_end"], success_once=m["success_once"],
                       first_success_step=m["first_success_step"], video=vids.get((m["task_id"], m["trial"])))
    assert m["T"] == 700 and m["fixed_horizon"], key
    per_trial.setdefault(m["trial"], []).append((key, m))
(RUN / "oracle_labels.json").write_text(json.dumps(labels, indent=0))
for k, lst in sorted(per_trial.items()):
    d = RUN / "panel" / f"trial{k}"
    (d / "videos").mkdir(parents=True, exist_ok=True)
    tmp = d / ".episode_log.jsonl.tmp"
    with open(tmp, "w") as f:
        for key, m in lst:
            v = labels[key]["video"]
            assert v is not None, key
            link = d / "videos" / v
            if not link.exists():
                try:
                    os.symlink(RUN / "videos" / v, link)
                except FileExistsError:
                    pass
            f.write(json.dumps(dict(task_id=m["task_id"], success=m["success_at_end"], env_steps=m["T"],
                                    success_once=m["success_once"], first_success_step=m["first_success_step"],
                                    key=key)) + "\n")
    os.replace(tmp, d / "episode_log.jsonl")
n = len(labels)
sa = sum(v["success_at_end"] for v in labels.values()); so = sum(v["success_once"] for v in labels.values())
print(f"{n} episodes; success_at_end {sa} ({100*sa/max(n,1):.1f}%), success_once {so} ({100*so/max(n,1):.1f}%); "
      f"trials {sorted(per_trial)}")
