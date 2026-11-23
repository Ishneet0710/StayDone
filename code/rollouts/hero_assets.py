"""High-resolution render assets of REAL episodes for the hero figures (no generated imagery).

Episodes: pi0.5 held-out task 16 trial 1 (moka pot) and FastWAM held-out task 290 trial 2 (basket).
Each branch is replayed in a FRESH env (repeated replays in one env are not bit-exact) and the success trace is
checked against the log:
  continue : logged actions, steps 1..520
  hold     : logged actions up to the StayDone stop step t, then 100 steps of zero motion, gripper at last command
Cameras: 'agentview' (rotated 180 deg exactly as the policy sees it) and 'threequarter' (the scene's spare camera
'agentview_up_15_30' re-posed at runtime as an elevated 3/4 front view; rendering only, physics untouched), 1024x1024.
Outputs per episode under paper/latex/figures/assets/hero/<episode>/:
  <cam>_<branch>.mp4                every frame (frame i = observation after i executed steps)
  <cam>_<branch>_key_<name>_f<i>.png key frames: first_success, staydone_stop, undo (continue), end520 / hold_end
  <cam>_<branch>_onion.png          ghosted composite of 6 frames from the stop step to the branch end
  <cam>_approach_onion.png          ghosted composite of 6 frames from 0 to the stop step
  <cam>_<branch>_eef_px.json        end-effector pixel (x=col, y=row) per frame, in the saved image orientation
  timeline.json                     per-step success predicate for both branches, StayDone logits (every 10 steps),
                                    stop step, key-frame indices, replay checks
  python hero_assets.py      (env_plus.sh, QPLAN_CLEAN_PROMPT=1; one GPU for EGL)
"""
import json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image
import imageio

sys.path.insert(0, "/mnt/nas/ishneet/qplan/FastWAM")
from libero.libero import benchmark
from experiments.libero.libero_utils import get_libero_env, get_libero_dummy_action
import robosuite.utils.camera_utils as CU

Q = Path("/mnt/nas/ishneet/qplan")
OUT = Q / "paper/latex/figures/assets/hero"
RES = 1024
T0, HOLD = 520, 100
EPISODES = [
    dict(name="pi05_task16_trial1_mokapot", pol="pi05", run="pi05_heldout_fixedH", task=16, trial=1),
    dict(name="fastwam_task290_trial2_basket", pol="fastwam", run="fastwam_heldout_fixedH", task=290, trial=2),
]
CAMS = {"agentview": "agentview", "threequarter": "agentview_up_15_30"}


def load(ep):
    R = Q / "data/rollouts" / ep["run"]
    if ep["pol"] == "fastwam":
        z = np.load(R / "libero_10" / f"task{ep['task']}" / f"trial{ep['trial']:03d}.npz", allow_pickle=True)
        return z["actions_exec"], z["success_trace"]
    z = np.load(R / "ep" / f"task{ep['task']}_trial{ep['trial']}.npz", allow_pickle=True)
    return z["actions"], z["succ_trace"]


def lookat_quat(pos, target):
    f = target - pos; f /= np.linalg.norm(f)
    x = np.cross(f, np.array([0.0, 0.0, 1.0])); x /= np.linalg.norm(x)
    y = np.cross(x, f); z = -f
    Rm = np.stack([x, y, z], 1)
    w = np.sqrt(max(0.0, 1 + Rm[0, 0] + Rm[1, 1] + Rm[2, 2])) / 2
    xq = (Rm[2, 1] - Rm[1, 2]) / (4 * w); yq = (Rm[0, 2] - Rm[2, 0]) / (4 * w); zq = (Rm[1, 0] - Rm[0, 1]) / (4 * w)
    return np.array([w, xq, yq, zq])


def setup_cams(sim, target):
    sim.model.vis.global_.offwidth = RES; sim.model.vis.global_.offheight = RES
    cid = sim.model.camera_name2id(CAMS["threequarter"])
    assert sim.model.cam_bodyid[cid] == 0, "spare camera must be attached to the world body"
    fv = sim.model.cam_pos[sim.model.camera_name2id("frontview")].copy()
    d = fv[:2] - target[:2]; r = np.linalg.norm(d) * 0.85; ang = np.arctan2(d[1], d[0]) + np.deg2rad(35)
    pos = np.array([target[0] + r * np.cos(ang), target[1] + r * np.sin(ang), target[2] + 0.75])
    sim.model.cam_pos[cid] = pos; sim.model.cam_quat[cid] = lookat_quat(pos, target)
    sim.model.cam_fovy[cid] = 40.0
    sim.forward()


def render(sim, cam):
    im = sim.render(RES, RES, camera_name=CAMS[cam])
    return np.ascontiguousarray(im[::-1, ::-1] if cam == "agentview" else im[::-1])


def eef_px(sim, cam, p):
    """returns ((u, v), world point, M). Pinhole projection with robosuite's camera matrix: M @ [p, 1] -> (u*w, v*w, w);
    (u, v) are upright image coordinates (x right, y down); see to_saved()."""
    M = CU.get_camera_transform_matrix(sim, CAMS[cam], RES, RES)
    h = M @ np.append(p, 1.0); u, v = h[0] / h[2], h[1] / h[2]
    return [float(u), float(v)], [float(x) for x in p], M.tolist()


def run_branch(ep, acts, tr_log, branch, stop):
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    task = suite.get_task(ep["task"]); init = suite.get_task_init_states(ep["task"])[0]
    env, _ = get_libero_env(task, 256, 42)
    if getattr(env, "noise", 0):
        env.noise = 0
    wait, dummy = (30, get_libero_dummy_action()) if ep["pol"] == "fastwam" else (10, [0.0] * 6 + [-1.0])
    env.reset(); obs = env.set_init_state(init)
    for _ in range(wait):
        obs, _, _, _ = env.step(dummy)
    sim = env.env.sim          # (reset can rebuild the sim, so take it afterwards)
    target = np.array([np.mean([sim.data.body_xpos[i][k] for i in range(1, sim.model.nbody)
                                if not any(s in (sim.model.body_id2name(i) or "") for s in ("robot", "gripper", "mount"))])
                       for k in range(3)])
    target[2] = max(target[2], 0.85)
    setup_cams(sim, target)
    frames = {c: [render(sim, c)] for c in CAMS}
    px = {c: [eef_px(sim, c, obs["robot0_eef_pos"])] for c in CAMS}
    # NOTE: px holds (uv, world, M); the saved-image mapping is fixed offline in fix_px() after checking the overlay
    tr = []
    n = T0 if branch == "continue" else stop
    for a in acts[:n]:
        obs, _, done, _ = env.step(np.asarray(a).tolist()); tr.append(bool(done))
        for c in CAMS:
            frames[c].append(render(sim, c)); px[c].append(eef_px(sim, c, obs["robot0_eef_pos"]))
    match = tr == [bool(x) for x in tr_log[:n]]
    if branch == "hold":
        g = float(np.asarray(acts[stop - 1])[-1])
        for _ in range(HOLD):
            obs, _, done, _ = env.step([0.0] * 6 + [g]); tr.append(bool(done))
            for c in CAMS:
                frames[c].append(render(sim, c)); px[c].append(eef_px(sim, c, obs["robot0_eef_pos"]))
    env.close()
    return frames, px, tr, match


def to_saved(uv, cam):
    u, v = uv
    # robosuite's camera matrix projects to UPRIGHT (OpenCV) image coords = raw render [::-1]; agentview is saved as
    # raw[::-1, ::-1], i.e. upright mirrored horizontally. Verified by hide-the-gripper difference renders.
    return (RES - 1 - u, v) if cam == "agentview" else (u, v)


def onion(frames, idx):
    """ghosted composite: newest frame crisp, older frames blended in where they differ (moving robot/objects)."""
    base = frames[idx[-1]].astype(np.float32); comp = base.copy()
    alphas = np.linspace(0.55, 0.2, len(idx) - 1)
    for a, i in zip(alphas, idx[-2::-1]):
        f = frames[i].astype(np.float32)
        m = (np.abs(f - base).max(-1, keepdims=True) > 18).astype(np.float32)
        comp = comp * (1 - a * m) + f * (a * m)
    return comp.clip(0, 255).astype(np.uint8)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    readme = ["# Hero-figure render assets (REAL replayed episodes; no generated imagery)", "",
              "Produced by `qplan_code/scripts/hero_assets.py`. Every branch is a fresh-env open-loop replay of the logged",
              "actions, checked against the logged per-step success trace (`timeline.json` -> replay_matches_log).",
              "Frame i = observation after i executed env steps (frame 0 = after the policy's settle steps).", ""]
    for ep in EPISODES:
        od = OUT / ep["name"]; od.mkdir(exist_ok=True)
        acts, tr_log = load(ep)
        fh = json.load(open(Q / "data/checks/fork_hold" / ep["pol"] / f"{ep['task']}_{ep['trial']}.json"))
        stop = int(fh["stop"])
        S = json.load(open(Q / f"verifier/crossfit2/deployed_{ep['pol']}_dense_on_{ep['pol']}_heldout.json"))[f"{ep['task']}_{ep['trial']}"]
        tl = dict(episode=ep, stop_step=stop, staydone_logits={int(k): float(v) for k, v in S.items()}, branches={})
        for branch in ("continue", "hold"):
            frames, px, tr, match = run_branch(ep, acts, tr_log, branch, stop)
            first = int(np.argmax(tr)) + 1 if any(tr) else None
            keys = {"first_success": first, "staydone_stop": stop}
            if branch == "continue":
                undo = None
                for i in range(len(tr) - 1, 0, -1):
                    if tr[i - 1] and not tr[i]:
                        undo = i + 1; break
                keys.update(undo=undo, end520=T0)
            else:
                keys.update(hold_end=stop + HOLD)
            for c in CAMS:
                fr = frames[c]
                w = imageio.get_writer(od / f"{c}_{branch}.mp4", fps=20, quality=9, macro_block_size=1)
                for f in fr:
                    w.append_data(f)
                w.close()
                for kname, ki in keys.items():
                    if ki is not None and ki < len(fr):
                        Image.fromarray(fr[ki]).save(od / f"{c}_{branch}_key_{kname}_f{ki}.png")
                end = len(fr) - 1
                Image.fromarray(onion(fr, list(np.linspace(stop, end, 6).astype(int)))).save(od / f"{c}_{branch}_onion.png")
                if branch == "continue":
                    Image.fromarray(onion(fr, list(np.linspace(0, stop, 6).astype(int)))).save(od / f"{c}_approach_onion.png")
                saved = [to_saved(uv, c) for uv, _, _ in px[c]]
                json.dump(dict(camera=c, resolution=[RES, RES], convention="pixel [x=col, y=row], origin top-left of the saved image",
                               px=[[round(a, 2), round(b, 2)] for a, b in saved],
                               eef_world=[w for _, w, _ in px[c]], world_to_pixel_raw=px[c][0][2],
                               raw_note="uv = M @ [p,1] (dehomogenised) indexes the raw sim.render array (col, row)"),
                          open(od / f"{c}_{branch}_eef_px.json", "w"))
                # debug overlay to verify the projection visually
                im = Image.fromarray(fr[keys["staydone_stop"]].copy())
                from PIL import ImageDraw
                d = ImageDraw.Draw(im)
                pts = [tuple(p) for p in saved[max(0, stop - 150):stop + 1]]
                d.line(pts, fill=(255, 200, 0), width=4)
                im.save(od / f"_check_{c}_{branch}_eefpath.png")
            tl["branches"][branch] = dict(success_trace=[bool(x) for x in tr], replay_matches_log=bool(match), key_frames=keys,
                                          n_frames=len(frames["agentview"]))
            print(ep["name"], branch, "replay matches log:", match, "keys:", keys, flush=True)
        json.dump(tl, open(od / "timeline.json", "w"))
        readme += [f"## {ep['name']} ({ep['pol']}, {ep['run']}, task {ep['task']}, trial {ep['trial']})",
                   f"- StayDone stop step: {stop}; key frames (continue): {tl['branches']['continue']['key_frames']}; "
                   f"(hold): {tl['branches']['hold']['key_frames']}",
                   f"- replay matches logged trace: continue {tl['branches']['continue']['replay_matches_log']}, "
                   f"hold {tl['branches']['hold']['replay_matches_log']}",
                   "- files: " + ", ".join(sorted(p.name for p in od.iterdir())), ""]
    readme += ["Cameras: `agentview` = the policy's camera (image rotated 180 deg as in the eval). `threequarter` = the scene's spare",
               "camera `agentview_up_15_30` re-posed at runtime to an elevated 3/4 front view (render only; physics untouched).",
               "`*_eef_px.json`: end-effector position projected into the saved image, one [x, y] per frame.",
               "`timeline.json`: per-step success predicate for both branches (index i = after step i+1), StayDone logits",
               "(dense head, every 10 steps, key = env step), stop step, key-frame indices.",
               "`_check_*_eefpath.png`: debug overlay (projected path up to the stop step) to verify the projection."]
    (OUT / "README.md").write_text("\n".join(readme) + "\n")


if __name__ == "__main__":
    main()
