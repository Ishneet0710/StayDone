"""python make_report.py -> prints markdown tables from metrics.json"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
M = json.load(open(f"{C.OUT}/metrics.json"))
f = lambda x: "n/a" if x is None or x != x else f"{x:.3f}"
rows = []
for m, r in M.items():
    if r.get("incomplete"): rows.append((-1, f"| {r['name']} | incomplete (n={r['n']}) |" + " |" * 9)); continue
    c = r.get("chunk"); rs = c["succ"]["rho"] if c else None; rf = c["fail"]["rho"] if c else None
    gap = (rs - rf) if c else None; ok = (r["within_task"] >= 0.75) and c is not None and gap >= 0.20
    rows.append((r["within_task"], f"| {r['name']} | {f(r['pooled'])} | **{f(r['within_task'])}** [{f(r['within_ci'][0])}, {f(r['within_ci'][1])}] | {f(r['mean_task_auc'])} ({r['n_tasks_ge5']}) | {f(r['lm_pooled'])} / {f(r['lm_within'])} | {f(rs)} / {f(rf)} | {f(c['fail']['end_minus_peak_norm']) if c else 'n/a'} | {f(r['gpu_s_per_ep'])} | {'PASS' if ok else 'FAIL'} |"))
rows.sort(key=lambda t: -t[0])
print("| model | pooled AUROC | within-task AUROC [95% CI] | mean per-task AUROC (n tasks) | length-matched AUROC pooled / within-task | Spearman(prog,time) succ / fail | fail end-minus-peak (norm.) | GPU-s / episode | rule |\n|---|---|---|---|---|---|---|---|---|")
for _, t in rows: print(t)
axes = sorted({a for r in M.values() if not r.get("incomplete") for a in r["axis"]})
print("\nPer-axis AUROC (scores z-scored within base task; n_fail in header row)\n")
first = next(r for r in M.values() if not r.get("incomplete"))
print("| model | " + " | ".join(f"{a} (nf={first['axis'][a]['nf']})" for a in axes) + " |\n|---|" + "---|" * len(axes))
for _, t in rows:
    pass
for m, r in sorted(M.items(), key=lambda kv: -(kv[1].get("within_task") or -1)):
    if r.get("incomplete"): continue
    print(f"| {r['name']} | " + " | ".join(f(r['axis'][a]['auc']) for a in axes) + " |")
print("\nVariants (secondary score definitions of the same model)\n\n| model / score | pooled | within-task | length-matched pooled / within |\n|---|---|---|---|")
for m, r in M.items():
    for vn, v in r.get("variants", {}).items():
        if v.get("incomplete"): continue
        print(f"| {r['name']} / {vn} | {f(v['pooled'])} | {f(v['within_task'])} | {f(v['lm_pooled'])} / {f(v['lm_within'])} |")
print("\nChunk progress detail (40 episodes: 20 succ / 20 fail)\n\n| model | rho succ (mean/median) | rho fail (mean/median) | end-minus-peak succ / fail (normalised by model's progress range) |\n|---|---|---|---|")
for m, r in M.items():
    c = r.get("chunk")
    if c: print(f"| {r['name']} | {f(c['succ']['rho'])} / {f(c['succ']['rho_med'])} | {f(c['fail']['rho'])} / {f(c['fail']['rho_med'])} | {f(c['succ']['end_minus_peak_norm'])} / {f(c['fail']['end_minus_peak_norm'])} |")
