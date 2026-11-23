"""pi0.5 version of make_panel_index.py: index data/rollouts/<run> (pi05_rollout.py output) for the reward-panel scorer and write oracle labels.
Layout identical to the engine-1 one: <run>/panel/trial{k}/{episode_log.jsonl, videos/ symlinks}; <run>/oracle_labels.json."""
import glob, json, os, re, sys
from pathlib import Path
DATA = Path("/mnt/nas/ishneet/qplan/data")
RUN = DATA / "rollouts" / (sys.argv[1] if len(sys.argv) > 1 else "pi05_fixedH")
vids = {}
for f in os.listdir(RUN / "videos"):
    m = re.search(r"task(\d+)_trial(\d+)--success=(True|False)", f)
    vids[(int(m[1]), int(m[2]))] = f
labels, per_trial = {}, {}
for fn in sorted(glob.glob(str(RUN / "episodes_w*.jsonl"))):
    for l in open(fn):
        m = json.loads(l)
        if (m["task_id"], m["trial"]) not in vids: continue
        assert m["T"] == 700, m
        labels[m["key"]] = dict(task_id=m["task_id"], trial=m["trial"], base=m["base"], T=m["T"], success_at_end=m["success_at_end"],
                                success_once=m["success_once"], first_success_step=m["first_success_step"],
                                video=vids[(m["task_id"], m["trial"])])
        per_trial.setdefault(m["trial"], []).append(m)
(RUN / "oracle_labels.json").write_text(json.dumps(labels, indent=0))
for k, lst in sorted(per_trial.items()):
    d = RUN / "panel" / f"trial{k}"; (d / "videos").mkdir(parents=True, exist_ok=True)
    with open(d / ".episode_log.jsonl.tmp", "w") as f:
        for m in lst:
            v = labels[m["key"]]["video"]; link = d / "videos" / v
            if not link.exists():
                try: os.symlink(RUN / "videos" / v, link)
                except FileExistsError: pass
            f.write(json.dumps(dict(task_id=m["task_id"], success=m["success_at_end"], env_steps=m["T"],
                                    success_once=m["success_once"], first_success_step=m["first_success_step"], key=m["key"])) + "\n")
    os.replace(d / ".episode_log.jsonl.tmp", d / "episode_log.jsonl")
n = len(labels); sa = sum(v["success_at_end"] for v in labels.values()); so = sum(v["success_once"] for v in labels.values())
print(f"{n} episodes; success_at_end {sa} ({100*sa/max(n,1):.1f}%), success_once {so} ({100*so/max(n,1):.1f}%); trials {sorted(per_trial)}")
