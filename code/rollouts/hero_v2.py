"""BiCAT-teaser-style hero assets: translucent coloured robot silhouettes over a clean scene, from REAL replays.

For each episode (CONTINUE branch = logged actions to step 520, fresh env, success trace checked against the log),
3/4 camera at 1024x1024:
  bg_clean_<when>.png        scene with the robot hidden (rendering only), at the StayDone stop / the undo / step 520
  frame_<f>.png, mask_<f>.png the rendered frame and the robot-only silhouette mask (render with vs without the robot)
  composite.png              silhouettes tinted BLUE #1f5fd6 (alpha .35; .22 before the first success) while the task is
                             not yet undone, CORAL #e8604c (alpha .35) from the undo on, over bg_clean_undo (objects in
                             their undone state)
  composite_crop.png         tight square-ish crop around the robot motion and the objects that moved (crop box in JSON)
  timeline.json              per-step success predicate (steps 1..520), StayDone logits (every 10 steps), stop step,
                             first success, undo step, selected frames + colours, replay check
  python hero_v2.py     (env_plus.sh, QPLAN_CLEAN_PROMPT=1)
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hero_assets as H          # load(), lookat_quat(), RES, Q, get_libero_env ...
from libero.libero import benchmark

OUT = H.Q / "paper/latex/figures/assets/hero_v2"
CAM = "agentview_up_15_30"
BLUE, CORAL = np.array([0x1f, 0x5f, 0xd6], float), np.array([0xe8, 0x60, 0x4c], float)
EPISODES = [
    dict(name="pi05_task16_trial1_mokapot", pol="pi05", run="pi05_heldout_fixedH", task=16, trial=1),
    dict(name="fastwam_task290_trial2_basket", pol="fastwam", run="fastwam_heldout_fixedH", task=290, trial=2),
    dict(name="pi05_task1986_trial1_microwave", pol="pi05", run="pi05_heldout_fixedH", task=1986, trial=1),
]


def robot_geoms(sim):
    bn = [sim.model.body_id2name(i) or "" for i in range(sim.model.nbody)]
    return [g for g in range(sim.model.ngeom) if any(s in bn[sim.model.geom_bodyid[g]] for s in ("robot0", "gripper0", "mount0"))]


def place_cam(sim):
    bn = [sim.model.body_id2name(i) or "" for i in range(sim.model.nbody)]
    objs = [i for i, n in enumerate(bn) if n.endswith("_main") and not any(s in n for s in ("robot", "gripper", "mount"))]
    pts = np.array([sim.data.body_xpos[i] for i in objs]) if objs else np.array([[0.0, 0.0, 0.9]])
    target = pts.mean(0); target[2] = max(target[2], 0.85)
    fv = sim.model.cam_pos[sim.model.camera_name2id("frontview")]
    ang = np.arctan2(fv[1] - target[1], fv[0] - target[0]) + np.deg2rad(35)
    pos = np.array([target[0] + 1.15 * np.cos(ang), target[1] + 1.15 * np.sin(ang), target[2] + 0.75])
    cid = sim.model.camera_name2id(CAM)
    sim.model.vis.global_.offwidth = H.RES; sim.model.vis.global_.offheight = H.RES
    sim.model.cam_pos[cid] = pos; sim.model.cam_quat[cid] = H.lookat_quat(pos, target); sim.model.cam_fovy[cid] = 42.0
    sim.forward()
    return target.tolist(), pos.tolist()


def shot(sim, hide=None):
    if hide is not None:
        old = sim.model.geom_rgba[hide].copy(); sim.model.geom_rgba[hide, 3] = 0.0
    im = np.ascontiguousarray(sim.render(H.RES, H.RES, camera_name=CAM)[::-1])
    if hide is not None:
        sim.model.geom_rgba[hide] = old
    return im


def clean_mask(m):
    from scipy import ndimage
    m = ndimage.binary_opening(m, iterations=1); m = ndimage.binary_closing(m, iterations=2)
    return ndimage.binary_fill_holes(m)


def run(ep):
    od = OUT / ep["name"]; od.mkdir(parents=True, exist_ok=True)
    acts, tr_log = H.load(ep)
    tr_log = [bool(x) for x in tr_log]
    stop = int(json.load(open(H.Q / "data/checks/fork_hold" / ep["pol"] / f"{ep['task']}_{ep['trial']}.json"))["stop"])
    lg = json.load(open(H.Q / f"verifier/crossfit2/deployed_{ep['pol']}_dense_on_{ep['pol']}_heldout.json"))[f"{ep['task']}_{ep['trial']}"]
    tr = tr_log[:H.T0]
    first = tr.index(True) + 1
    undo = max(i + 1 for i in range(1, H.T0) if tr[i - 1] and not tr[i])
    assert not any(tr[undo - 1:]), "not a stable undo"
    sel = sorted(set([int(first * 0.35), int(first * 0.7), first, stop, (stop + undo) // 2, undo,
                      (undo + H.T0) // 2, H.T0]))
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    task = suite.get_task(ep["task"]); init = suite.get_task_init_states(ep["task"])[0]
    env, _ = H.get_libero_env(task, 256, 42)
    if getattr(env, "noise", 0):
        env.noise = 0
    wait, dummy = (30, H.get_libero_dummy_action()) if ep["pol"] == "fastwam" else (10, [0.0] * 6 + [-1.0])
    env.reset(); env.set_init_state(init)
    for _ in range(wait):
        env.step(dummy)
    sim = env.env.sim
    target, campos = place_cam(sim)
    hide = robot_geoms(sim)
    got, bgs, rtr = {}, {}, []
    for i, a in enumerate(acts[:H.T0]):
        _, _, done, _ = env.step(np.asarray(a).tolist()); rtr.append(bool(done)); f = i + 1
        if f in sel:
            got[f] = (shot(sim), shot(sim, hide))
        for name, step in (("stop", stop), ("undo", undo), ("end520", H.T0)):
            if f == step:
                bgs[name] = shot(sim, hide) if f not in got else got[f][1]
    env.close()
    match = rtr == tr
    for name, im in bgs.items():
        Image.fromarray(im).save(od / f"bg_clean_{name}.png")
    comp = bgs["undo"].astype(float); union = np.zeros((H.RES, H.RES), bool); frames_meta = []
    for f in sel:
        full, norobot = got[f]
        m = clean_mask(np.abs(full.astype(int) - norobot.astype(int)).max(-1) > 12)
        union |= m
        Image.fromarray(full).save(od / f"frame_{f:03d}.png"); Image.fromarray((m * 255).astype(np.uint8)).save(od / f"mask_{f:03d}.png")
        col, a = (CORAL, 0.35) if f >= undo else (BLUE, 0.22 if f < first else 0.35)
        luma = full.astype(float).mean(-1, keepdims=True) / 255.0
        tint = col[None, None, :] * (0.55 + 0.45 * luma)            # keep a little of the robot's shading
        comp = np.where(m[..., None], comp * (1 - a) + tint * a, comp)
        frames_meta.append(dict(frame=f, colour="coral" if f >= undo else "blue", alpha=a,
                                phase="after_undo" if f >= undo else ("success_holds" if f >= first else "before_success")))
    comp = comp.clip(0, 255).astype(np.uint8)
    Image.fromarray(comp).save(od / "composite.png")
    moved = np.abs(bgs["stop"].astype(int) - bgs["undo"].astype(int)).max(-1) > 15
    ys, xs = np.nonzero(union | moved)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = x1 - x0, y1 - y0; side = max(w, h) * 1.12
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = side, max(h * 1.12, 0.8 * side)
    box = [int(max(0, cx - bw / 2)), int(max(0, cy - bh / 2)), int(min(H.RES, cx + bw / 2)), int(min(H.RES, cy + bh / 2))]
    Image.fromarray(comp).crop(box).save(od / "composite_crop.png")
    tl = dict(episode=ep, camera=CAM, camera_pos=campos, camera_target=target, resolution=[H.RES, H.RES],
              stop_step=stop, first_success=first, undo_step=undo, replay_matches_log=bool(match),
              success_predicate_steps_1_to_520=[bool(x) for x in rtr],
              staydone_logits={int(k): float(v) for k, v in lg.items()}, staydone_rule="k=4 consecutive checks (every 10 steps) above thr",
              frames=frames_meta, crop_box_xyxy=box)
    json.dump(tl, open(od / "timeline.json", "w"))
    print(ep["name"], "replay matches:", match, "first", first, "stop", stop, "undo", undo, "frames", sel, flush=True)
    return tl


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tls = [run(ep) for ep in EPISODES]
    lines = ["# hero_v2: translucent robot silhouettes over real replays (BiCAT-teaser style)", "",
             "Script: `qplan_code/scripts/hero_v2.py`. CONTINUE branch only (logged actions to step 520), fresh env, 3/4",
             "camera (scene spare camera re-posed at runtime; rendering only), 1024x1024. Robot masks = render with vs without",
             "the robot geoms (alpha 0), thresholded and cleaned. BLUE #1f5fd6 = before the undo (alpha .22 before the first",
             "success, .35 while success holds); CORAL #e8604c (alpha .35) = after the success is undone. Background =",
             "robot-free render at the undo step, so the object is shown in its undone state.", ""]
    for tl in tls:
        e = tl["episode"]
        lines += [f"## {e['name']} ({e['pol']}, {e['run']}, task {e['task']}, trial {e['trial']})",
                  f"- first success {tl['first_success']}, StayDone stop {tl['stop_step']}, undo {tl['undo_step']} (stable: "
                  f"predicate false from the undo to 520); replay matches logged trace: {tl['replay_matches_log']}",
                  f"- silhouette frames: " + ", ".join(f"{m['frame']} ({m['colour']})" for m in tl["frames"]),
                  f"- crop box (x0,y0,x1,y1): {tl['crop_box_xyxy']}",
                  "- files: composite.png, composite_crop.png, bg_clean_{stop,undo,end520}.png, frame_NNN.png / mask_NNN.png "
                  "per silhouette frame, timeline.json", ""]
    lines += ["`timeline.json`: success_predicate_steps_1_to_520[i] = env success after step i+1; staydone_logits keyed by",
              "env step (checks every 10 steps); stop/first_success/undo steps; frames with colour/alpha/phase; crop box."]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
