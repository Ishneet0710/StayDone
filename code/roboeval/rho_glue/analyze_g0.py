"""G0: success under terminate-at-success. usage: analyze_g0.py RUN_DIR"""
import json, glob, sys, collections
D = sys.argv[1]; REF = {"cube_handover": .80, "lift_pot": .71, "lift_tray": .99, "pack_box": .50, "pick_single_book_from_table": .85,
                         "rotate_valve": .69, "stack_single_book_shelf": .77, "stack_two_blocks": .55}
rows = [json.loads(l) for f in glob.glob(D + "/episodes_w*.jsonl") for l in open(f)]
bad = [r for r in rows if "error" in r]; rows = [r for r in rows if "error" not in r]
by = collections.defaultdict(list)
for r in rows: by[r["task"]].append(r)
tot = n = 0; wall = 0
for t, L in sorted(by.items()):
    s = sum(r["termination"] == "success" for r in L); tot += s; n += len(L)
    print(f"{t:30s} {s:3d}/{len(L):<3d} = {s/len(L):.2f}   (paper {REF[t]:.2f})  fail={sum(r['termination']=='fail' for r in L)} unhealthy={sum(r['termination']=='unhealthy' for r in L)}")
print(f"{'OVERALL':30s} {tot}/{n} = {tot/n:.3f}  (paper 0.734 / task-mean of refs {sum(REF.values())/8:.3f}); errors={len(bad)}")
print("sum of episode wall seconds", sum(r["wall"] for r in rows), "mean", sum(r["wall"] for r in rows) / len(rows))
