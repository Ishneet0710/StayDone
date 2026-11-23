"""Summarise a recorded rollout run: success, latency, Q statistics, weight concentration, finiteness.

  python scripts/smoke_summary.py <run> [<run> ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qplan.episodes import DATA_ROOT, list_episodes, load_episode


def main():
    for run in sys.argv[1:]:
        eps = list_episodes(DATA_ROOT / "rollouts" / run)
        rows, lat_s, lat_q, spread, wmax, qv, finite = [], [], [], [], [], [], True
        cstd, cpair, gdis = [], [], []
        for p in eps:
            a, m = load_episode(p, images=False)
            rows.append((m["task_id"], m["trial"], m["success"], m["T"], m["J"]))
            lat_s += a["lat_sample"][1:].tolist(); lat_q += a["lat_q"][1:].tolist()
            finite &= bool(np.isfinite(a["candidates"].astype(np.float32)).all() and np.isfinite(a["chunk"]).all())
            if np.isfinite(a["cand_q"]).all():
                spread += (a["cand_q"].max(1) - a["cand_q"].min(1)).tolist()
                qv += a["cand_q"].ravel().tolist()
            elif m["mode"] in ("qweighted", "argmax"):
                finite = False
            wmax += a["weights"].max(1).tolist()
            c = a["candidates"].astype(np.float32)                      # [J,N,H,7]
            cstd.append(c[..., :6].std(1).mean(axis=(1, 2)))             # per-record mean std over candidates
            cpair.append(np.abs(c[:, :, None, :10, :6] - c[:, None, :, :10, :6]).max(axis=(3, 4)).mean(axis=(1, 2)))
            gs = np.sign(c[..., :10, 6])
            gdis.append((np.abs(gs.mean(1)) < 1).any(-1))               # candidates disagree on gripper in executed part
            assert a["candidates"].shape[1:] == (m["N"], m["H"], 7)
            assert len(a["t"]) == m["J"] and np.all(np.diff(a["t"]) == m["stride"])
            assert a["actions_exec"].shape[0] == m["T"]
            # executed actions == first `stride` actions of each record's chunk
            for j, tj in enumerate(a["t"]):
                seg = a["actions_exec"][tj: tj + m["stride"]]
                assert np.allclose(seg, a["chunk"][j, : len(seg)], atol=1e-6), (p, j)
        out = dict(run=run, episodes=len(rows), successes=int(sum(r[2] for r in rows)),
                   per_episode=rows, finite=finite,
                   lat_sample_med_ms=1e3 * float(np.median(lat_s)) if lat_s else None,
                   lat_q_med_ms=1e3 * float(np.median(lat_q)) if lat_q else None,
                   q_mean=float(np.mean(qv)) if qv else None, q_min=float(np.min(qv)) if qv else None,
                   q_max=float(np.max(qv)) if qv else None,
                   q_spread_med=float(np.median(spread)) if spread else None,
                   w_max_med=float(np.median(wmax)),
                   cand_std_xyzrot_med=float(np.median(np.concatenate(cstd))),
                   cand_pairwise_maxabs_exec10_med=float(np.median(np.concatenate(cpair))),
                   frac_replans_gripper_disagree=float(np.mean(np.concatenate(gdis))), w_uniform=1.0 / load_episode(eps[0], images=False)[1]["N"])
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
