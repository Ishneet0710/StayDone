"""Zero-shot judges on RoboEval prefixes (locked protocol sec. 6): head camera, stored frames t = 10,20,...,cut, RoboEval task-description
instruction. TOPReward-32B: identical to qplan_code/scripts/topreward_prefix.py (all frames as a 2 fps video; s_top from the first/last
3 prefix margins, yn on the whole prefix, m_last). Robometer-4B: reward_panel Robometer.score (16 uniform frames of the prefix).
usage: judge_score.py JUDGE(topreward|robometer) JOBS.json SHARD NSHARD   jobs [{policy, split, tag, cut}]
out: sd/judges/<judge>/<policy>/<split>/<tag>_c<cut>.json {comps, n_frames, cut, secs}"""
import sys, os, json, time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "/home/menlo/brain/ishneet/StayDone/code/reward_panel")
J, jf, sh, ns = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
R = Path("/mnt/nas/ishneet/qplan/roboeval"); OUT = R / "sd/judges" / J
DESC = {"lift_pot": "Grip the kitchen pot by its handles and raise it above the table.",
        "lift_tray": "Grasp the breakfast tray with the two grippers and lift it clear of the source table.",
        "pack_box": "Have each arm interact with the two-flap packing box and close both flaps until the opening is fully covered.",
        "pick_single_book_from_table": "Grip the target book on the table and lift it up.",
        "rotate_valve": "Rotate each valve counterclockwise.",
        "stack_single_book_shelf": "Pick up the book from the table and place it in contact with one of the shelves.",
        "stack_two_blocks": "Manipulate two cubes placed on the table so that they are stacked.",
        "cube_handover": "Pass a cube between the robot's two arms."}
CAMEL = {"LiftPot": "lift_pot", "LiftTray": "lift_tray", "PackBox": "pack_box", "PickSingleBookFromTable": "pick_single_book_from_table",
         "RotateValve": "rotate_valve", "StackSingleBookShelf": "stack_single_book_shelf", "StackTwoBlocks": "stack_two_blocks", "CubeHandover": "cube_handover"}
jobs = json.load(open(jf))[sh::ns]
from models import REG, prefix_lengths
S = REG["topreward_32b" if J == "topreward" else "robometer_4b"]()
cache = (None, None)
for j in jobs:
    od = OUT / j["policy"] / j["split"]; od.mkdir(parents=True, exist_ok=True); of = od / f"{j['tag']}_c{j['cut']}.json"
    if of.exists(): continue
    fam = j["tag"].rsplit("_", 2)[0]; instr = DESC[CAMEL.get(fam, fam)]
    base = R / ("runs/coll" if j["policy"] == "pi05" else "rho/runs/coll") / j["split"] / "frames" / f"{j['tag']}.npz"
    if cache[0] != base:
        z = np.load(base); cache = (base, (list(z["t"]), z["head"]))
    ts, H = cache[1]
    sub = [Image.fromarray(np.transpose(H[i], (1, 2, 0))) for i, t in enumerate(ts) if t <= j["cut"]]
    t0 = time.time()
    if J == "topreward":
        n = len(sub); pl = prefix_lengths(n); need = sorted(set(pl[:3] + pl[-3:]))
        m = {p: S.margin(sub[:p], instr) for p in need}; yn = S.yn(sub, instr)
        comps = dict(s_top=float(np.mean([m[p] for p in pl[-3:]]) - np.mean([m[p] for p in pl[:3]])), yn=float(yn), m_last=float(m[pl[-1]]))
    else:
        comps = S.score(sub, None, instr, "full")["comps"]
    json.dump(dict(comps=comps, n_frames=len(sub), cut=j["cut"], secs=round(time.time() - t0, 2)), open(str(of) + ".tmp", "w")); os.replace(str(of) + ".tmp", of)
    print(of.name, f"{time.time()-t0:.1f}s", flush=True)
