"""Does stopping SAVE the state? (reviewer R9) Replay-and-fork test on the held-out attempts 2-3.

For each selected episode: replay the logged actions (same env construction as the rollout: init state 0, env seed 42,
dummy wait steps; open-loop replay is deterministic, verifier/traces_check 101/101 exact) up to the locked STOP step t,
checking the replayed success trace against the logged one, then FORK from scratch twice:
  (i)  CONTINUE: the logged actions from t to 520 (the fixed-520 baseline); predicate at step 520
  (ii) HOLD: 100 env steps of zero motion (xyz/rot deltas 0) with the gripper at its last commanded value; predicate
       at t+100 (and whether it ever flips during the hold)
Also records the max displacement of every non-robot body over each branch, to separate real state change from a
predicate-only flip. Classes (episodes successful at the stop step):
  hold_keeps        success at t and after 100 hold steps
  drift_loses       success at t, lost during the hold, and an object moved >= 1 cm or a non-robot joint changed
                    >= 0.05 (rad / quaternion units / m; covers rotations, knobs, drawers)
  predicate_only    success at t, predicate false after the hold, with neither
  not_success_at_t  (spoiled stops) reported separately
STOP decisions: verifier/crossfit2/deployed_<pol>_dense_on_<pol>_heldout.json + locked.json (k consecutive checks every
10 steps before 520 with logit > thr).
  python fork_hold.py POLICY SHARD NSHARDS     (env_plus.sh, QPLAN_CLEAN_PROMPT=1; GPU only for EGL rendering)
Output: data/checks/fork_hold/<policy>/<task>_<trial>.json ; strips/*.png for 3 rescued episodes per policy.
"""
import json, os, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/FastWAM")
from libero.libero import benchmark
from experiments.libero.libero_utils import get_libero_env, get_libero_dummy_action

Q = Path("/mnt/nas/ishneet/qplan")
R = Q / "data/rollouts"
OUT = Q / "data/checks/fork_hold"
C, T0, HOLD = 10, 520, 100
CHECKS = list(range(C, T0, C))
POL, SH, NS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
RUN = {"fastwam": "fastwam_heldout_fixedH", "pi05": "pi05_heldout_fixedH"}[POL]
WAIT, DUMMY = (30, get_libero_dummy_action()) if POL == "fastwam" else (10, [0.0] * 6 + [-1.0])


def load_ep(t, k):
    if POL == "fastwam":
        z = np.load(R / RUN / "libero_10" / f"task{t}" / f"trial{k:03d}.npz", allow_pickle=True)
        return z["actions_exec"], z["success_trace"]
    z = np.load(R / RUN / "ep" / f"task{t}_trial{k}.npz", allow_pickle=True)
    return z["actions"], z["succ_trace"]


def stop_step(logits, rule):
    sc = np.array([logits[str(t)] for t in CHECKS])
    k, thr = rule["k"], rule["thr"]
    for j in range(len(sc)):
        if j >= k - 1 and sc[j - k + 1:j + 1].min() > thr:
            return CHECKS[j]
    return T0


def selection():
    rule = json.load(open(Q / "verifier/crossfit2/locked.json"))[POL]["rule"]
    S = json.load(open(Q / f"verifier/crossfit2/deployed_{POL}_dense_on_{POL}_heldout.json"))
    groups = {"rescued": [], "kept": [], "spoiled": []}
    for key, lg in sorted(S.items()):
        t, k = map(int, key.split("_"))
        if k not in (1, 2):
            continue
        st = stop_step(lg, rule)
        if st >= T0:
            continue
        _, tr = load_ep(t, k)
        a, b = bool(tr[st - 1]), bool(tr[T0 - 1])
        if a and not b: groups["rescued"].append((t, k, st))
        elif a and b: groups["kept"].append((t, k, st))
        elif b and not a: groups["spoiled"].append((t, k, st))
    rng = random.Random(0)
    kept = rng.sample(groups["kept"], min(30, len(groups["kept"])))
    sel = [("rescued", x) for x in groups["rescued"][:60]] + [("kept", x) for x in kept] + [("spoiled", x) for x in groups["spoiled"]]
    strips = {x for g, x in sel if g == "rescued"}
    strips = set(sorted(strips)[:3])
    return rule, sel, strips, {g: len(v) for g, v in groups.items()}


def body_pos(env):
    sim = env.env.sim
    names = [sim.model.body_id2name(i) for i in range(sim.model.nbody)]
    keep = [i for i, n in enumerate(names) if n and not any(s in n.lower() for s in ("robot", "gripper", "mount", "world", "base", "link", "finger"))]
    return np.array([sim.data.body_xpos[i].copy() for i in keep])


def obj_qpos(env):
    """qpos of every non-robot joint (free-joint positions + quaternions, hinge/slide articulations such as knobs and
    drawers), so rotations and articulations count as state change too."""
    sim = env.env.sim; out = []
    for j in range(sim.model.njnt):
        n = sim.model.joint_id2name(j) or ""
        if any(x in n.lower() for x in ("robot", "gripper", "mount")):
            continue
        a = sim.model.jnt_qposadr[j]
        w = {0: 7, 1: 4, 2: 1, 3: 1}[int(sim.model.jnt_type[j])]
        out.append(sim.data.qpos[a:a + w].copy())
    return np.concatenate(out) if out else np.zeros(0)


def replay(env, init, acts, upto):
    env.reset(); obs = env.set_init_state(init)
    for _ in range(WAIT):
        obs, _, _, _ = env.step(DUMMY)
    tr = []
    for a in acts[:upto]:
        obs, _, done, _ = env.step(np.asarray(a).tolist()); tr.append(bool(done))
    return obs, tr


def frame(obs):
    return np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])


def main():
    rule, sel, strip_eps, counts = selection()
    sel = sel[SH::NS]
    od = OUT / POL; (od / "strips").mkdir(parents=True, exist_ok=True)
    if SH == 0:
        json.dump(dict(rule=rule, group_counts_attempts23=counts, n_selected=len(selection()[1])), open(od / "_selection.json", "w"), indent=1)
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    env, cur = None, None
    for grp, (t, k, st) in sel:
        f = od / f"{t}_{k}.json"
        if f.exists():
            continue
        acts, tr_log = load_ep(t, k)
        task = suite.get_task(t); init = suite.get_task_init_states(t)[0]

        def new_env():
            # a FRESH env per replay branch: repeated replays in one env object are not bit-exact
            e, _ = get_libero_env(task, 256, 42)
            if getattr(e, "noise", 0):
                e.noise = 0      # sensor-noise axis only blurs the image; physics unaffected
            return e
        env = new_env()
        want_strip = (t, k, st) in strip_eps
        # (i) continue to 520
        obs, tr = replay(env, init, acts, st)
        match = tr == [bool(x) for x in tr_log[:st]]
        p0 = body_pos(env); q0 = obj_qpos(env); fr_c = [frame(obs)]
        cont = []
        for i, a in enumerate(acts[st:T0]):
            obs, _, done, _ = env.step(np.asarray(a).tolist()); cont.append(bool(done))
            if want_strip and (i + 1) % max(1, (T0 - st) // 5) == 0 and len(fr_c) < 6:
                fr_c.append(frame(obs))
        disp_c = float(np.abs(body_pos(env) - p0).max()) if len(p0) else 0.0
        dq_c = float(np.abs(obj_qpos(env) - q0).max()) if len(q0) else 0.0
        # (ii) hold for 100 steps (fresh env + fresh replay, checked against the log)
        env.close(); env = new_env()
        obs, tr_h = replay(env, init, acts, st)
        match_h = tr_h == [bool(x) for x in tr_log[:st]]
        g = float(np.asarray(acts[st - 1])[-1])
        hold_act = [0.0] * 6 + [g]
        p0h = body_pos(env); q0h = obj_qpos(env); fr_h = [frame(obs)]; hold = []
        for i in range(HOLD):
            obs, _, done, _ = env.step(hold_act); hold.append(bool(done))
            if want_strip and (i + 1) % 20 == 0 and len(fr_h) < 6:
                fr_h.append(frame(obs))
        disp_h = float(np.abs(body_pos(env) - p0h).max()) if len(p0h) else 0.0
        dq_h = float(np.abs(obj_qpos(env) - q0h).max()) if len(q0h) else 0.0
        succ_t = bool(tr[-1]) if tr else False
        if not succ_t:
            cls = "not_success_at_t"
        elif hold[-1]:
            cls = "hold_keeps"
        elif disp_h >= 0.01 or dq_h >= 0.05:
            cls = "drift_loses"
        else:
            cls = "predicate_only"
        env.close(); env = None
        r = dict(group=grp, task=t, trial=k, stop=st, replay_matches_log=bool(match), hold_replay_matches_log=bool(match_h),
                 success_at_stop=succ_t,
                 continue_success_520=bool(cont[-1]), continue_logged_520=bool(tr_log[T0 - 1]),
                 hold_success_end=bool(hold[-1]), hold_ever_false=bool(not all(hold)), hold_gripper=g,
                 max_obj_disp_continue_m=disp_c, max_obj_disp_hold_m=disp_h, max_obj_qpos_change_continue=dq_c,
                 max_obj_qpos_change_hold=dq_h, cls=cls)
        json.dump(r, open(f, "w"))
        if want_strip:
            from PIL import Image
            Image.fromarray(np.concatenate(fr_c[:6], 1)).save(od / "strips" / f"{t}_{k}_continue.png")
            Image.fromarray(np.concatenate(fr_h[:6], 1)).save(od / "strips" / f"{t}_{k}_hold.png")
        print(json.dumps(r), flush=True)
    if env is not None:
        env.close()


if __name__ == "__main__":
    main()
