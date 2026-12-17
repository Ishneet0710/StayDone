"""StayDone on RoboEval (locked protocol LOCKED_PROTOCOL.txt). Phases:
  renderjobs POL          -> sd/render_jobs_<pol>.json (training-pool rollouts whose first success s is not a stored check frame)
  cutenc POL              -> sd/cutfeat/<pol>/<tag>.npz (DINOv2 of rendered first-success frames; GPU)
  train POL               -> sd/logits_<pol>.json  {cont|cut: {oof|test: {tag: {t: logit}}}}  (GPU)
  judgejobs POL [test]    -> sd/judge_jobs_<pol>_<split>.json (timer cuts)
  fit POL                 -> sd/fit_<pol>.json (stop rule, OOF stops, accept thresholds, readouts)
  testjobs POL            -> sd/replays/jobs_test_<pol>.json (stops: N, timer, StayDone stop, oracle)
  eval POL                -> sd/results_<pol>.txt"""
import sys, json, glob, itertools
import numpy as np
sys.path.insert(0, "/mnt/nas/ishneet/qplan/roboeval/sd"); sys.path.insert(0, "/mnt/nas/ishneet/qplan/verifier")
from re_common import *
ORD = list(itertools.permutations(range(3)))
GRID = np.arange(-6, 12.001, 0.25)
PH, pol = sys.argv[1], sys.argv[2]
CAMS = ["head", "left_wrist", "right_wrist"]


def pool(need_feats=True):
    return episodes(pol, "train", need_feats) + episodes(pol, "val", need_feats)


def checks(e):
    return list(range(10, e["N"], 10))          # stop opportunities before N (fallback N)


# ---------------------------------------------------------------- cut positives
if PH == "renderjobs":
    J = [dict(split=e["split"], tag=e["tag"], s=e["s"]) for e in pool(False) if e["s"] is not None and e["s"] % 10 and not (e["early"] and e["s"] >= e["L"])]
    json.dump(J, open(SD / f"render_jobs_{pol}.json", "w")); print(pol, "render jobs", len(J)); sys.exit()

if PH == "cutenc":
    import torch
    from PIL import Image
    sys.path.insert(0, "/mnt/nas/ishneet/qplan/qplan_code"); from qplan.features import DinoEncoder
    enc = DinoEncoder(device="cuda", dtype=torch.float16); od = SD / "cutfeat" / pol; od.mkdir(parents=True, exist_ok=True)
    rs = lambda a: np.asarray(Image.fromarray(np.transpose(a, (1, 2, 0))).resize((224, 224), Image.BILINEAR))
    vd = []
    for f in sorted(glob.glob(str(SD / "render" / pol / "*.npz"))):
        of = od / Path(f).name; z = np.load(f); vd.append((float(z["vmean"]), float(z["vfrac"]), float(z["vdiff"])))
        if of.exists(): continue
        x = torch.cat([enc.encode_cam(np.stack([rs(z[c])])) for c in CAMS], 1).half().cpu().numpy()[0]
        np.savez(of, s=int(z["s"]), feat=x)
    v = np.array([x for x in vd if x[0] >= 0]); print(pol, "encoded", len(vd), "pixel check: n", len(v), "mean|d| mean", v[:, 0].mean().round(4),
                                                      "frac>2 mean", v[:, 1].mean().round(4), "max|d| max", v[:, 2].max()); sys.exit()


# ---------------------------------------------------------------- verifiers
def train_heads(D, key, epochs=30):
    import torch, torch.nn.functional as F
    from train_head import Head
    torch.manual_seed(0)
    X = torch.tensor(np.concatenate([d[key][0] for d in D if d[key] is not None])); Y = torch.tensor(np.concatenate([d[key][1] for d in D if d[key] is not None]))
    B = torch.tensor(np.concatenate([np.full(len(d[key][1]), d["e"]["task"]) for d in D if d[key] is not None]))
    m = Head(ntask=8, ntok=51).cuda(); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.05)
    n = len(Y); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=epochs * ((n + 255) // 256))
    for ep in range(epochs):
        perm = torch.randperm(n); m.train()
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            loss = F.binary_cross_entropy_with_logits(m(X[idx].cuda(), B[idx].cuda()), Y[idx].cuda())
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m.eval(), n, float(Y.float().mean())


def cut_samples(e, pos, cap=8):
    rng = np.random.default_rng([e["task"], e["seed"]]); grid = sorted(t for t in pos if t <= e["L"])
    if e["s"] is not None and not (e["early"] and e["s"] >= e["L"]):
        s = e["s"]; pre = [j for j in grid if j < s]; hard = pre[-2:]; rest = pre[:-2]
        neg = hard + (rng.choice(rest, min(len(rest), cap - len(hard)), replace=False).tolist() if rest else [])
        return [(j, 0) for j in neg], s
    return [(grid[-1], 0)] + [(j, 0) for j in rng.choice(grid[:-1], min(cap - 1, len(grid) - 1), replace=False).tolist()], None


if PH == "train":
    import torch
    E = pool(); Ft = folds(E); T = episodes(pol, "test", True); D = []
    for e in E:
        pos, f = feats(pol, e); fr = sorted(t for t in pos if t <= e["L"])
        d = dict(e=e, F=f, pos=pos, cont=(f[[pos[t] for t in fr]], np.array([float(e["succ"][t - 1]) for t in fr], np.float32)))
        neg, s = cut_samples(e, pos)
        xs = [f[[pos[j] for j, _ in neg]]] if neg else []; ys = [0.0] * len(neg)
        if s is not None:
            if s in pos: xs.append(f[[pos[s]]])
            else: xs.append(np.load(SD / "cutfeat" / pol / f"{e['tag']}.npz")["feat"][None].astype(f.dtype))
            ys.append(1.0)
        d["cut"] = (np.concatenate(xs), np.array(ys, np.float32)); D.append(d)
    out = {}
    for key in ("cont", "cut"):
        ms = []
        for k in range(5):
            m, n, pr = train_heads([d for d in D if Ft[d["e"]["tag"]] != k], key); ms.append(m)
            print(pol, key, "fold", k, "n", n, "pos frac", round(pr, 3), flush=True)
        oof, tst = {}, {}
        with torch.no_grad():
            for d in D:
                e = d["e"]; ts = [t for t in sorted(d["pos"]) if t <= e["N"]]
                x = torch.tensor(d["F"][[d["pos"][t] for t in ts]]).cuda(); b = torch.full((len(ts),), e["task"]).cuda()
                oof[e["tag"]] = dict(zip(map(str, ts), ms[Ft[e["tag"]]](x, b).cpu().numpy().tolist()))
            for e in T:
                pos, f = feats(pol, e); ts = [t for t in sorted(pos) if t <= e["N"]]
                x = torch.tensor(f[[pos[t] for t in ts]]).cuda(); b = torch.full((len(ts),), e["task"]).cuda()
                tst[e["tag"]] = dict(zip(map(str, ts), torch.stack([m(x, b) for m in ms]).mean(0).cpu().numpy().tolist()))
        out[key] = dict(oof=oof, test=tst)
        torch.save([m.state_dict() for m in ms], SD / f"heads_{pol}_{key}.pt")
    json.dump(out, open(SD / f"logits_{pol}.json", "w")); print("saved logits", flush=True); sys.exit()


# ---------------------------------------------------------------- rules
def first_fire(sc, k, grid):
    mw = np.array([sc[j - k + 1:j + 1].min() if j >= k - 1 else -np.inf for j in range(len(sc))])
    fire = mw[None, :] > grid[:, None] if len(sc) else np.zeros((len(grid), 0), bool)
    return np.where(fire.any(1), fire.argmax(1), len(sc)) if len(sc) else np.zeros(len(grid), int)


def stop_of(e, lg, rule):
    """learned stop; checks visible only up to the end of the logged episode"""
    if rule["k"] == 0: return e["N"]
    ch = [t for t in checks(e) if str(t) in lg]
    sc = np.array([lg[str(t)] for t in ch]); j = int(first_fire(sc, rule["k"], np.array([rule["thr"]]))[0])
    return ch[j] if j < len(ch) else e["N"]


def select_rule(E, S):
    best = None; per = {}
    for k in (1, 2, 3, 4):
        tot = np.zeros(len(GRID))
        for e in E:
            ch = [t for t in checks(e) if str(t) in S[e["tag"]]]; sc = np.array([S[e["tag"]][str(t)] for t in ch])
            y = np.array([pred(e, t) for t in ch] + [pred(e, e["N"])], float)
            tot += y[first_fire(sc, k, GRID)] - y[-1]
        d = tot / len(E); sm = np.convolve(np.pad(d, 2, mode="edge"), np.ones(5) / 5, mode="valid"); per[k] = (d, sm)
        for j in range(len(GRID)):
            c = (round(sm[j], 12), k, GRID[j])
            if best is None or c > best: best = c
    if best[0] <= 0: return dict(k=0, thr=float("inf"), sm_delta=0.0, raw_delta=0.0)
    k, thr = best[1], best[2]; j = int(np.where(GRID == thr)[0][0])
    return dict(k=int(k), thr=float(thr), sm_delta=float(best[0]), raw_delta=float(per[k][0][j]))


def acc_thr(E, score, tau):
    """closed-form exchangeable 3-attempt retry objective per task (tasks equal weight); Y = predicate at the stop (fail rule)"""
    forced = np.array([e["early"] and tau[e["tag"]] >= e["L"] for e in E])      # ended (fail/unhealthy) before the stop: kept failure
    sc = np.array([np.inf if f else score[e["tag"]] for e, f in zip(E, forced)], float)
    Y = np.array([pred(e, tau[e["tag"]]) for e in E], float); tk = np.array([e["task"] for e in E])
    vals = np.unique(np.quantile(sc[~forced], np.linspace(0, 1, 401))); best = None
    for thr in np.concatenate([[np.inf], vals[::-1]]):
        A = (sc > thr) | forced; S_ = []; At = []
        for k in range(8):
            m = tk == k; a = np.mean(A[m] & (Y[m] > 0)); p = np.mean(A[m]); y = np.mean(Y[m])
            S_.append(a + (1 - p) * a + (1 - p) ** 2 * y); At.append(1 + (1 - p) + (1 - p) ** 2)
        c = (round(float(np.mean(S_)), 12), -float(np.mean(At)))
        if best is None or c > best: best, bt = c, thr
    return float(bt), best[0]


def judge(name, split, tag, cut, comp):
    f = SD / "judges" / name / pol / split / f"{tag}_c{cut}.json"
    return json.loads(f.read_text())["comps"][comp] if f.exists() else None


if PH == "judgejobs":
    TM = json.load(open(SD / f"timers_{pol}.json")); split = sys.argv[3] if len(sys.argv) > 3 else "train"
    E = (episodes(pol, "train") + episodes(pol, "val")) if split == "train" else episodes(pol, "test")
    J = [dict(policy=pol, split=e["split"], tag=e["tag"], cut=TM[e["fam"]]) for e in E if not (e["early"] and TM[e["fam"]] >= e["L"])]
    json.dump(J, open(SD / f"judge_jobs_{pol}_{split}.json", "w")); print(pol, split, "judge jobs", len(J)); sys.exit()

if PH == "fit":
    E = pool(); TM = json.load(open(SD / f"timers_{pol}.json")); LG = json.load(open(SD / f"logits_{pol}.json"))
    oof = LG["cont"]["oof"]; rule = select_rule(E, oof)
    tauS = {e["tag"]: stop_of(e, oof[e["tag"]], rule) for e in E}; tauT = {e["tag"]: TM[e["fam"]] for e in E}
    fit = dict(rule=rule, timers=TM, thr={})
    lgv = lambda S, tau: {e["tag"]: S[e["tag"]].get(str(tau[e["tag"]])) for e in E}
    fit["thr"]["timer|cont"] = acc_thr(E, lgv(oof, tauT), tauT)
    fit["thr"]["timer|cut"] = acc_thr(E, lgv(LG["cut"]["oof"], tauT), tauT)
    fit["thr"]["staydone|cont"] = acc_thr(E, lgv(oof, tauS), tauS)
    for jn, comps in (("topreward", ("yn", "s_top")), ("robometer", ("succ_last", "prog_last"))):
        res = {}
        for comp in comps:
            sc = {e["tag"]: judge(jn, e["split"], e["tag"], tauT[e["tag"]], comp) for e in E}
            miss = sum(v is None and not (e["early"] and tauT[e["tag"]] >= e["L"]) for e, v in zip(E, sc.values()))
            if miss: print(f"WARNING {jn} {comp}: {miss} training scores missing"); continue
            res[comp] = acc_thr(E, sc, tauT)
        if res:
            comp = max(res, key=lambda c: (res[c][1], c == comps[0])); fit["thr"][f"timer|{jn}"] = (res[comp][0], res[comp][1], comp)
            fit[f"readouts_{jn}"] = {c: v[1] for c, v in res.items()}
    fit["oof_stop_mean"] = float(np.mean(list(tauS.values())))
    json.dump(fit, open(SD / f"fit_{pol}.json", "w"), indent=1); print(json.dumps(fit, indent=1)); sys.exit()

if PH == "testjobs":
    fit = json.load(open(SD / f"fit_{pol}.json")); LG = json.load(open(SD / f"logits_{pol}.json")); T = episodes(pol, "test", True); J = []
    for e in T:
        st = {e["N"], fit["timers"][e["fam"]], stop_of(e, LG["cont"]["test"][e["tag"]], fit["rule"]), oracle_stop(e)}
        J += [dict(split="test", tag=e["tag"], S=s) for s in sorted(st) if s <= e["L"] and not (e["early"] and s >= e["L"])]
    json.dump(J, open(SD / "replays" / f"jobs_test_{pol}.json", "w")); print(pol, "test replay jobs", len(J)); sys.exit()

# ---------------------------------------------------------------- evaluation (test)
if PH == "eval":
    fit = json.load(open(SD / f"fit_{pol}.json")); LG = json.load(open(SD / f"logits_{pol}.json")); T = episodes(pol, "test", True)
    rep = {}
    for f in glob.glob(str(SD / "replays" / f"test_{pol}_*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if "error" not in r: rep[(r["tag"], r["S"])] = r
    A = {(e["task"], e["inst"], e["attempt"]): e for e in T}
    inst = sorted({(k, i) for (k, i, a) in A if all((k, i, aa) in A for aa in range(3))})
    out = []; P = lambda s: (print(s, flush=True), out.append(s))
    forced = lambda e, S: e["early"] and S >= e["L"]
    def res(e, S):
        if forced(e, S): return dict(end=0, pred_at_stop=0, all_hold=0)
        r = rep.get((e["tag"], S))
        if r is None: raise KeyError(("missing replay", e["tag"], S))
        return dict(end=int(r["end"]), pred_at_stop=int(r["pred_at_stop"]), all_hold=int(r["all_hold"]))
    TM = fit["timers"]; rule = fit["rule"]
    tauN = {e["tag"]: e["N"] for e in T}; tauT = {e["tag"]: TM[e["fam"]] for e in T}
    tauS = {e["tag"]: stop_of(e, LG["cont"]["test"][e["tag"]], rule) for e in T}; tauO = {e["tag"]: oracle_stop(e) for e in T}
    hasO = {e["tag"]: oracle_stop(e) < e["N"] or (e["N"] <= e["L"] and all(e["succ"][e["N"] - 10:e["N"]]) and not forced(e, e["N"])) for e in T}
    def acc_of(name, tau):
        if name == "cont": S = LG["cont"]["test"]; th = fit["thr"][("staydone" if tau is tauS else "timer") + "|cont"][0]; return lambda e: S[e["tag"]][str(tau[e["tag"]])] > th
        if name == "cut": S = LG["cut"]["test"]; th = fit["thr"]["timer|cut"][0]; return lambda e: S[e["tag"]][str(tau[e["tag"]])] > th
        th, _, comp = fit["thr"][f"timer|{name}"]
        return lambda e: judge(name, "test", e["tag"], tau[e["tag"]], comp) > th
    def controller(tau, acc, n_att):
        per = {}; recs = []
        for (k, i) in inst:
            for o in ORD:
                steps = 0
                for n, a in enumerate(o[:n_att]):
                    e = A[(k, i, a)]; steps += tau[e["tag"]]
                    if n == n_att - 1 or forced(e, tau[e["tag"]]) or acc(e): break
                r = res(e, tau[e["tag"]]); recs.append(((k, i), r, n + 1, steps))
                p = per.setdefault(k, []); p.append(r["end"])
        return recs, per
    rows = {}
    def official(e): return int(e["s"] is not None and e["s"] <= min(e["N"], e["L"]))
    rows["1 official first success by N (reference)"] = None
    rows["2 Base (run to N, freeze)"] = controller(tauN, None, 1)
    rows["3 timer alone"] = controller(tauT, None, 1)
    for nm, j in (("4 timer + TOPReward-32B", "topreward"), ("5 timer + Robometer-4B", "robometer"), ("6 timer + cut verifier", "cut"), ("7 timer + continued verifier", "cont")):
        rows[nm] = controller(tauT, acc_of(j, tauT), 3) if (j in ("cut", "cont") or f"timer|{j}" in fit["thr"]) else None
    rows["8 StayDone stop, 1 attempt"] = controller(tauS, None, 1)
    rows["9 full StayDone (stop + accept, 3 attempts)"] = controller(tauS, acc_of("cont", tauS), 3)
    rows["10a oracle stop, 1 attempt"] = controller(tauO, None, 1)
    rows["10b oracle stop, 3 attempts"] = controller(tauO, lambda e: hasO[e["tag"]], 3)
    fams = CFG[pol]["fams"]
    P(f"## [{pol}] RoboEval test {len(inst)} instances x 3 attempts, 6 orders; stops by N; persistent = predicate at end of 100-step freeze (replay)")
    P(f"  timers {TM} | StayDone rule {rule} | thresholds { {k: (round(v[0], 4) if isinstance(v, (list, tuple)) else v) for k, v in fit['thr'].items()} }")
    P(f"  {'row':46s} {'persist':>8s} {'at stop':>8s} {'all-hold':>8s} {'att':>5s} {'steps':>6s} | " + " ".join(f"{f[:10]:>10s}" for f in fams))
    for nm, v in rows.items():
        if nm.startswith("1 "):
            pf = {k: [official(A[(k, i, a)]) for (kk, i) in inst if kk == k for a in range(3)] for k in range(8)}
            P(f"  {nm:46s} {100*np.mean([official(A[(k, i, a)]) for (k, i) in inst for a in range(3)]):8.2f} {'':>8s} {'':>8s} {1:5.2f} {'':>6s} | " + " ".join(f"{100*np.mean(pf[k]):10.1f}" for k in range(8)))
            continue
        if v is None: P(f"  {nm:46s} (judge scores missing)"); continue
        recs, per = v
        P(f"  {nm:46s} {100*np.mean([r['end'] for _, r, _, _ in recs]):8.2f} {100*np.mean([r['pred_at_stop'] for _, r, _, _ in recs]):8.2f} "
          f"{100*np.mean([r['all_hold'] for _, r, _, _ in recs]):8.2f} {np.mean([a for _, _, a, _ in recs]):5.2f} {np.mean([s for _, _, _, s in recs]):6.0f} | "
          + " ".join(f"{100*np.mean(per[k]):10.1f}" for k in range(8)))
    # keep rates by history (Table V style), per accepting row, over all test attempts that are not forced failures
    for stop_nm, tau, names in (("timer", tauT, ["topreward", "robometer", "cut", "cont"]), ("StayDone stop", tauS, ["cont"])):
        cat = {}
        for e in T:
            S = tau[e["tag"]]
            if forced(e, S): cat[e["tag"]] = "f"; continue
            r = res(e, S)
            cat[e["tag"]] = "d" if r["end"] else "c" if r["pred_at_stop"] else "b" if any(e["succ"][:S]) else "a"
        cnt = {c: sum(1 for v in cat.values() if v == c) for c in "abcdf"}
        P(f"  keep rates at the {stop_nm} (never / lost by stop / lost in freeze / holds), n = {cnt['a']} / {cnt['b']} / {cnt['c']} / {cnt['d']}; ended by fail/unhealthy before the stop {cnt['f']}")
        for j in names:
            if j not in ("cut", "cont") and f"timer|{j}" not in fit["thr"]: continue
            ac = acc_of(j, tau)
            kr = [np.mean([ac(e) for e in T if cat[e["tag"]] == c]) if cnt[c] else float("nan") for c in "abcd"]
            P(f"    {j:10s}: " + " / ".join(f"{x:.2f}" for x in kr) + f" | good rejected {sum(1 for e in T if cat[e['tag']] == 'd' and not ac(e))}/{cnt['d']}")
    P(f"  replays used {len(rep)}, prefix mismatches {sum(not r['exact'] for r in rep.values())}")
    P("  attempt-1 (r0) official first success by N per task: " + ", ".join(f"{fams[k]} {100*np.mean([official(A[(k, i, 0)]) for (kk, i) in inst if kk == k]):.0f}" for k in range(8))
      + f" | overall {100*np.mean([official(A[(k, i, 0)]) for (k, i) in inst]):.1f}")
    (SD / f"results_{pol}.txt").write_text("\n".join(out) + "\n")
