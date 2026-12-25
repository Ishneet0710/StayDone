"""Paired, replay-checked development estimates. All choices share B seed indices."""
import argparse
import json
from pathlib import Path

import numpy as np
from options import NAMES, NOW, WAIT, FINISH, NATIVE

# Stable tie order. The scheduler is the fallback in the full comparison.
CORE = (FINISH, NOW, WAIT)
ALL = (NATIVE, FINISH, NOW, WAIT)
GOALS = ["left", "right"]


def panel(records, n_starts):
    """Return outcomes [reset, draw, goal, decision] and pre-B validity [reset, decision]."""
    if n_starts < 2 or len(records) != n_starts:
        raise ValueError("manifest count mismatch")
    seen, ys, vs, rs = set(), [], [], []
    for record in records:
        key = record["reset"]
        if not key or key in seen or record["goals"] != GOALS:
            raise ValueError("invalid reset or goal order")
        seen.add(key)
        if record["status"] == "no_trigger":
            if "y" in record or "valid" in record:
                raise ValueError("untreated start has labels")
            rs.append(-1)
            ys.append(np.zeros((4, 2, 4)))
            vs.append(np.zeros(4))
            continue
        if record["status"] != "paired" or record["replay_ok"] is not True:
            raise ValueError("resolve replay or infrastructure failures before scoring")
        r, idle = record["remaining"], record["idle"]
        seeds = record["b_seeds"]
        if (type(r) is not int or not 0 <= r <= 5 or type(idle) is not int
                or not 1 <= idle <= 25 - r or len(seeds) != 4 or len(set(seeds)) != 4):
            raise ValueError("bad timing or B draw schedule")
        y, v = np.asarray(record["y"]), np.asarray(record["valid"])
        if y.shape != (4, 2, 4) or v.shape != (4,):
            raise ValueError("incomplete panel or invalid label shape")
        if not (np.isin(y, [0, 1]).all() and np.isin(v, [0, 1]).all()) or (y > v).any():
            raise ValueError("ordered success requires valid transfer")
        if r == 0 and ((y[..., :3] != y[..., :1]).any() or (v[:3] != v[0]).any()):
            raise ValueError("zero-duration alternatives must reuse one execution")
        ys.append(y)
        vs.append(v)
        rs.append(r)
    return np.asarray(ys, dtype=float), np.asarray(vs, dtype=float), np.array(rs)


def select(fit, test, arms):
    """Fit on different B noise from scoring. No policy in this function is deployable."""
    fit, test = fit[..., list(arms)], test[..., list(arms)]
    n = len(fit)
    by_goal = fit.argmax(axis=-1)
    shared = fit.mean(axis=1).argmax(axis=-1)
    rows, cols = np.arange(n)[:, None], np.arange(fit.shape[1])[None, :]
    return (test[rows, cols, by_goal].mean(axis=1),
            test[rows, cols, shared[:, None]].mean(axis=1))


def repeated_choice(y, arms):
    a, b = y[:, :2].mean(1), y[:, 2:].mean(1)
    one, two = select(a, b, arms), select(b, a, arms)
    return tuple((x + z) / 2 for x, z in zip(one, two))


def fixed_rules(y, arms):
    """Development check. Learn one rule or one per target side on OTHER layouts."""
    z = y.mean(axis=1)[..., list(arms)]
    others = z.sum(axis=0, keepdims=True) - z
    shared = others.mean(axis=1).argmax(axis=-1)
    by_side = others.argmax(axis=-1)
    rows, cols = np.arange(len(z))[:, None], np.arange(z.shape[1])[None, :]
    return dict(fixed=float(z[rows, cols, shared[:, None]].mean()),
                by_side=float(z[rows, cols, by_side].mean()))


def interval(x):
    """Paired bootstrap. Exactly one independent layout per row."""
    if not len(x):
        return None
    rng = np.random.default_rng(1712)
    samples = rng.choice(x, size=(4000, len(x)), replace=True).mean(axis=1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(samples, .025)),
                hi=float(np.quantile(samples, .975)))


def summarize(records, n_starts):
    y, v, r = panel(records, n_starts)
    rates = y.mean(axis=(1, 2))
    result = dict(starts=len(r), missing_trigger=int((r < 0).sum()),
                  zero_tail=int((r == 0).sum()), nonempty_tail=int((r > 0).sum()),
                  mean_success={name: float(rates[:, j].mean()) for j, name in enumerate(NAMES)},
                  valid_transfers={name: int(v[:, j].sum()) for j, name in enumerate(NAMES)})
    contrasts = {}
    for i, j in ((FINISH, WAIT), (WAIT, NOW), (FINISH, NOW), (FINISH, NATIVE)):
        delta = rates[:, i] - rates[:, j]
        valid = (v[:, i] == 1) & (v[:, j] == 1)
        contrasts[NAMES[i] + "_minus_" + NAMES[j]] = dict(
            per_start=interval(delta), positive=int((delta > 0).sum()),
            negative=int((delta < 0).sum()), ties=int((delta == 0).sum()),
            both_valid_n=int(valid.sum()), both_valid=interval(delta[valid]))
    result["paired"] = contrasts
    for name, arms in (("core", CORE), ("with_schedule", ALL)):
        goal, shared = repeated_choice(y, arms)
        result[name] = dict(goal_specific=float(goal.mean()), shared=float(shared.mean()),
                            extra=interval(goal - shared),
                            leave_one_layout_out=fixed_rules(y, arms))
    # A strict qualitative interaction requires opposite signs on each independent half,
    # in the SAME direction twice. Exclude all ties and invalid transfers.
    dw = y[..., FINISH] - y[..., WAIT]
    x, z = dw[:, :2].mean(1), dw[:, 2:].mean(1)
    flip = (x[:, 0] * x[:, 1] < 0) & (x * z > 0).all(axis=1)
    result["repeated_finish_wait_reversals"] = [
        record["reset"] for record, ok in zip(records, flip) if ok]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--starts", type=int, default=32)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.path.read_text().splitlines() if line.strip()]
    print(json.dumps(summarize(rows, args.starts), indent=2, allow_nan=False))
