"""Render assets for a Force2Act-Fig.5-style qualitative grid (fresh test set; REAL replays, fresh env per replay, replay checked
against the logged per-step success trace). Agentview (policy camera, rotated 180 deg as in eval), 1024x1024.
Per instance (natural attempt order 0,1,2; locked controllers, grid_thresholds.json):
  StayDone run   : the accepted attempt replayed to its StayDone stop, then the 100-step hold; key frames approach / success reached /
                   StayDone stop / hold end
  fixed cap      : attempt 0 replayed to 520, then the hold; frames at 520 and hold end
  clock+Robometer: the attempt the controller returns, replayed to its clock stop, then the hold; hold-end frame
Also: logged per-step success trace of the StayDone attempt (to 700), success during the hold, StayDone logits every 10 steps,
key-object pixel (body position projected into the saved agentview image) at each saved frame.
  python filmstrip.py   (env_plus.sh, QPLAN_CLEAN_PROMPT=1, MUJOCO_EGL_DEVICE_ID set)"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
from hero_assets import setup_cams, render, eef_px, to_saved, CAMS, RES
sys.path.insert(0, "/mnt/nas/ishneet/qplan/FastWAM")
from libero.libero import benchmark
from experiments.libero.libero_utils import get_libero_env, get_libero_dummy_action
Q = Path("/mnt/nas/ishneet/qplan"); OUT = Q / "paper/latex/figures/assets/filmstrip"; HOLD = 100; HZ = 20.0
RUNS = {"fastwam": "fastwam_fresh_test", "pi05": "pi05_fresh_test"}
# chosen from verifier/crossfit2 selection: fixed cap and clock+Robometer fail after the hold, StayDone succeeds after the hold
PICK = [dict(pol="pi05", task=746, key="moka_pot", sd_att=0, sd_stop=270, ck_att=0, ck_stop=420),
        dict(pol="fastwam", task=2005, key="microdoor", sd_att=0, sd_stop=290, ck_att=0, ck_stop=510),
        dict(pol="pi05", task=535, key="chocolate_pudding", sd_att=0, sd_stop=250, ck_att=0, ck_stop=320),
        dict(pol="pi05", task=492, key="book", sd_att=1, sd_stop=200, ck_att=0, ck_stop=190)]


def load(pol, t, k):
    R = Q / "data/rollouts" / RUNS[pol]
    if pol == "fastwam":
        z = np.load(R / "libero_10" / f"task{t}" / f"trial{k:03d}.npz", allow_pickle=True); return z["actions_exec"], z["success_trace"]
    z = np.load(R / "ep" / f"task{t}_trial{k}.npz", allow_pickle=True); return z["actions"], z["succ_trace"]


def replay(pol, t, k, stop, save_steps, keyword):
    acts, tr_log = load(pol, t, k)
    suite = benchmark.get_benchmark_dict()["libero_10"](); task = suite.get_task(t); init = suite.get_task_init_states(t)[0]
    env, _ = get_libero_env(task, 256, 42)
    if getattr(env, "noise", 0): env.noise = 0
    wait, dummy = (30, get_libero_dummy_action()) if pol == "fastwam" else (10, [0.0] * 6 + [-1.0])
    env.reset(); env.set_init_state(init)
    for _ in range(wait): env.step(dummy)
    sim = env.env.sim; sim.model.vis.global_.offwidth = RES; sim.model.vis.global_.offheight = RES
    names = [sim.model.body_id2name(i) or "" for i in range(sim.model.nbody)]
    bid = next((i for i, n in enumerate(names) if keyword in n and "robot" not in n), None)
    frames, px, tr = {}, {}, []
    def snap(step):
        frames[step] = render(sim, "agentview")
        if bid is not None:
            uv, _, _ = eef_px(sim, "agentview", sim.data.body_xpos[bid].copy()); px[step] = list(to_saved(uv, "agentview"))
    if 0 in save_steps: snap(0)
    for s, a in enumerate(acts[:stop], 1):
        _, _, done, _ = env.step(np.asarray(a).tolist()); tr.append(bool(done))
        if s in save_steps: snap(s)
    match = tr == [bool(x) for x in tr_log[:stop]]
    g = float(np.asarray(acts[stop - 1])[-1]); htr = []
    for h in range(1, HOLD + 1):
        _, _, done, _ = env.step([0.0] * 6 + [g]); htr.append(bool(done))
        if stop + h in save_steps: snap(stop + h)
    env.close()
    return frames, px, match, htr, tr_log, (names[bid] if bid is not None else None)


def main():
    manifest = []
    sd_logits = {p: json.load(open(Q / f"verifier/crossfit2/deployed_dense_fresh_all_{p}.json")) for p in ("fastwam", "pi05")}
    fresh = {r["task_id"]: r for r in json.load(open(Q / "verifier/fresh_test_split.json"))["fresh_test"]}
    for P in PICK:
        pol, t = P["pol"], P["task"]; inst = f"{pol}_fresh_task{t}"; od = OUT / inst; od.mkdir(parents=True, exist_ok=True)
        _, tr_sd = load(pol, t, P["sd_att"]); fs = int(np.argmax(tr_sd)) + 1 if tr_sd.any() else None
        approach = max(10, int(round((fs or P["sd_stop"]) * 0.45 / 10)) * 10)
        keys = {"approach": approach, "success_reached": fs if fs and fs <= P["sd_stop"] else None, "staydone_stop": P["sd_stop"], "staydone_hold_end": P["sd_stop"] + HOLD}
        steps = {v for v in keys.values() if v is not None}
        fr, px, m1, h1, log_sd, objname = replay(pol, t, P["sd_att"], P["sd_stop"], steps, P["key"])
        fr2, px2, m2, h2, _, _ = replay(pol, t, 0, 520, {520, 520 + HOLD}, P["key"])
        fr3, px3, m3, h3, _, _ = replay(pol, t, P["ck_att"], P["ck_stop"], {P["ck_stop"] + HOLD}, P["key"])
        paths = {}
        for nm, s in keys.items():
            if s is None: continue
            f = od / f"staydone_att{P['sd_att']}_{nm}_s{s}.png"; Image.fromarray(fr[s]).save(f); paths[nm] = str(f.relative_to(OUT))
        for nm, s, src in (("fixedcap_at520", 520, fr2), ("fixedcap_hold_end", 620, fr2), ("clock_robometer_hold_end", P["ck_stop"] + HOLD, fr3)):
            f = od / f"{nm}_s{s}.png"; Image.fromarray(src[s]).save(f); paths[nm] = str(f.relative_to(OUT))
        lgk = sd_logits[pol][f"{t}_{P['sd_att']}"]
        rec = dict(instance=inst, policy=pol, task_id=t, base_task=fresh[t]["base"], axis=fresh[t]["axis"], task_name=fresh[t]["name"],
                   control_hz=HZ, frames=paths,
                   times_steps={**{k: v for k, v in keys.items() if v is not None}, "fixedcap_at520": 520, "fixedcap_hold_end": 620,
                                "clock_robometer_stop": P["ck_stop"], "clock_robometer_hold_end": P["ck_stop"] + HOLD},
                   times_s={k: round(v / HZ, 2) for k, v in keys.items() if v is not None},
                   outcome_after_hold={"fixed_cap": bool(h2[-1]), "clock_robometer": bool(h3[-1]), "staydone": bool(h1[-1])},
                   attempts={"staydone": P["sd_att"], "fixed_cap": 0, "clock_robometer": P["ck_att"]},
                   staydone_trace=dict(success_logged_steps_1_to_700=[bool(x) for x in log_sd], success_during_hold=h1,
                                       first_success_step=fs, stop_step=P["sd_stop"],
                                       logits_every_10_steps={int(k): round(v, 3) for k, v in lgk.items()}),
                   fixedcap_success_during_hold=h2, clock_robometer_success_during_hold=h3,
                   key_object=dict(body=objname, pixel_xy_saved_agentview={**{f"staydone_{k}": px.get(v) for k, v in keys.items() if v is not None},
                                   "fixedcap_hold_end": px2.get(620), "clock_robometer_hold_end": px3.get(P["ck_stop"] + HOLD)}),
                   replay_matches_log={"staydone": m1, "fixed_cap": m2, "clock_robometer": m3})
        manifest.append(rec); print(json.dumps({k: rec[k] for k in ("instance", "outcome_after_hold", "replay_matches_log", "times_steps")}), flush=True)
    json.dump(dict(note=__doc__, resolution=[RES, RES], instances=manifest), open(OUT / "manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
