"""Rho, 200 development runs. How much does the best timer from the other seven tasks leave on a held-out task?
Outcome here = success predicate at the stop (no 100-step hold replay yet), so every number is slightly high."""
import collections, glob, re, sys
import numpy as np
N, H = 250, 375
by = collections.defaultdict(list)
for f in sorted(glob.glob(sys.argv[1] + "/*.npz")):
    s = np.load(f)["succ"].astype(bool); s = np.r_[s, np.zeros(max(0, H - len(s)), bool)][:H]
    by[re.match(r"(.*)_\d+_r\d+", f.split("/")[-1])[1]].append(s)
by = {k: np.array(v) for k, v in by.items()}; T = np.arange(10, N + 1, 10)
curve = {k: v[:, T - 1].mean(0) for k, v in by.items()}
def oracle(s):  # first step that has held for 10 steps in a row, else the limit
    out = []
    for r in s:
        run = np.convolve(r[:N], np.ones(10), "valid") == 10
        out.append(r[np.argmax(run) + 9] if run.any() else r[N - 1])
    return np.mean(out)
rows = []
for k in by:
    others = np.mean([curve[j] for j in by if j != k], 0); t = T[len(T) - 1 - np.argmax(others[::-1])]
    rows.append((k, by[k][:, :N].any(1).mean(), curve[k][-1], curve[k][t // 10 - 1], t, curve[k].max(), T[curve[k].argmax()], oracle(by[k])))
print("%-28s reached  run-on  timer(others)  own timer   perfect stop" % "held-out task")
for r in rows: print("%-28s %5.2f   %5.2f   %5.2f @%3d    %5.2f @%3d   %5.2f" % r)
m = np.array([[r[1], r[2], r[3], r[5], r[7]] for r in rows]).mean(0)
print("%-28s %5.3f   %5.3f   %5.3f         %5.3f        %5.3f" % ("mean", *m))
