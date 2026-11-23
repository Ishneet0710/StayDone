import glob, json, numpy as np
R = "/mnt/nas/ishneet/qplan/data/rollouts/pi05_probe"
ns = json.load(open("/mnt/nas/ishneet/qplan/third_party/openpi_assets/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json"))["norm_stats"]["actions"]
rng = (np.array(ns["q99"]) - np.array(ns["q01"]))[:6]
C, X = [], []
for f in sorted(glob.glob(R + "/probes/*.npz")):
    d = np.load(f); C.append(d["cand"]); X.append(d["executed"])
C = np.concatenate(C); X = np.concatenate(X)                    # [K,N,10,7], [K,10,7]
def stats(c, x):
    sd = c[..., :6].std(1)                                     # std over the N candidates, per (probe, dim)
    return dict(std=float(sd.mean()), std_over_q_range=float((sd / rng).mean()), std_over_mean_abs=float(sd.mean() / np.abs(x[..., :6]).mean()))
first = stats(C[:, :, 0], X[:, 0]); chunk = stats(C[:, :, :5], X[:, :5])
g1 = float((np.sign(C[:, :, 0, 6]).std(1) > 0).mean())
g5 = float((np.abs(np.sign(C[:, :, :5, 6]).mean(1)) < 1).any(-1).mean())
print(json.dumps(dict(n_episodes=len(glob.glob(R + "/probes/*.npz")), n_probes=len(C), first_action=first, first5_actions=chunk,
                      gripper_disagree_first_action=g1, gripper_disagree_any_of_first5=g5), indent=1))
