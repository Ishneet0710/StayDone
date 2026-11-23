"""Cloning error of a LoRA row vs frozen pi0.5: mean |xyz| difference of the EXECUTED actions (first 5 of the chunk) at identical
observations (train-half rollout frames at replan times), same noise seed; reference = frozen vs frozen with another noise seed.
  python pi05_cloning_error.py <exp> [n_obs]   (openpi venv, one GPU, ~16 GB)"""
import sys, json, glob, random, numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/third_party/openpi/src")
from openpi.training import config as C
from openpi.policies import policy_config as P
exp = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
ck0 = "/mnt/nas/ishneet/qplan/third_party/openpi_assets/openpi-assets/checkpoints/pi05_libero"
ck1 = f"/mnt/nas/ishneet/qplan/third_party/openpi/checkpoints/pi05_libero_lora_qplan/{exp}/1499"
pf = P.create_trained_policy(C.get_config("pi05_libero"), ck0)
pl = P.create_trained_policy(C.get_config("pi05_libero_lora_qplan"), ck1)
rnd = random.Random(0); files = sorted(glob.glob("/mnt/nas/ishneet/qplan/data/rollouts/pi05_fixedH/ep/*.npz")); rnd.shuffle(files)
obs = []
for f in files[:n]:
    d = np.load(f); tt = d["tt"]; j = rnd.choice([i for i, t in enumerate(tt) if t % 10 == 0 and t < 700])   # replan-aligned frames
    obs.append({"observation/image": d["img"][j], "observation/wrist_image": d["wrist"][j], "observation/state": d["state"][tt[j]], "prompt": str(d["instruction"])})
def run(pol, seed):
    r = np.random.RandomState(seed); out = []
    for o in obs:
        out.append(pol.infer(o, noise=r.randn(10, 32).astype(np.float32))["actions"][:5])
    return np.stack(out)                                         # [n,5,7] env units
a_f1, a_f2, a_l1 = run(pf, 1), run(pf, 2), run(pl, 1)
xyz = lambda a, b: float(np.abs(a[..., :3] - b[..., :3]).mean())
grip = lambda a, b: float((np.sign(a[..., 6]) != np.sign(b[..., 6])).mean())
res = dict(exp=exp, n_obs=len(obs), lora_vs_frozen_same_seed_xyz=xyz(a_l1, a_f1), frozen_vs_frozen_other_seed_xyz=xyz(a_f2, a_f1),
           mean_abs_xyz_action=float(np.abs(a_f1[..., :3]).mean()), lora_vs_frozen_grip_flip=grip(a_l1, a_f1), frozen_vs_frozen_grip_flip=grip(a_f2, a_f1))
print(json.dumps(res, indent=1)); open(f"/mnt/nas/ishneet/qplan/data/rollouts/pi05_cloning_{exp}.json", "w").write(json.dumps(res))
