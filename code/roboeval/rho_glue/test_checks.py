"""Protocol checks on the test split: (a) start-state hash identical across the 3 attempts of each instance, (b) env.fail steps, (c) reproduction check: first success by 250 on attempt 1 (r0) vs Rho's
published per-task numbers, (d) (task, seed) disjointness between every run directory and the collection splits, seed bands used."""
import json, glob, collections, sys
from pathlib import Path
R = Path("/mnt/nas/ishneet/qplan/roboeval/rho/runs")
TASKS = ["lift_pot", "lift_tray", "pack_box", "pick_single_book_from_table", "rotate_valve", "stack_single_book_shelf", "stack_two_blocks", "cube_handover"]
PUB = {"cube_handover": .80, "lift_pot": .71, "lift_tray": .99, "pack_box": .50, "pick_single_book_from_table": .85, "rotate_valve": .69, "stack_single_book_shelf": .77, "stack_two_blocks": .55}
def load(d): return [json.loads(l) for f in sorted(glob.glob(str(R / d / "episodes_w*.jsonl"))) for l in open(f)]
test = load("coll/test"); err = [r for r in test if "error" in r]; test = [r for r in test if "error" not in r]
print("test attempts", len(test), "errors", len(err))
by = collections.defaultdict(list)
for r in test: by[(r["task"], r["seed"])].append(r)
mis = {t: 0 for t in TASKS}; inst = collections.Counter(); inc = collections.Counter()
for (t, s), L in by.items():
    inst[t] += 1
    if len(L) != 3: inc[t] += 1
    if len({r["init_hash"] for r in L}) != 1: mis[t] += 1
print("(a) start-state hash mismatches (instances whose 3 attempts do not share one start hash):", sum(mis.values()), "of", sum(inst.values()), "instances;", dict(mis), "; instances with !=3 attempts:", sum(inc.values()))
print("(b) env.fail ends (attempts, first step): ", {t: sorted(r["steps"] for r in test if r["task"] == t and r["termination"] == "fail") for t in TASKS})
print("    other terminations:", collections.Counter(r["termination"] for r in test))
print("(c) reproduction: first success by 250 on attempt 1 (r0) vs published (Rho paper Table 22, 300 trials/task); also all 3 attempts")
tot = [0, 0]; tot_all = [0, 0]
for t in TASKS:
    r0 = [r for r in test if r["task"] == t and r["repeat"] == 0]; al = [r for r in test if r["task"] == t]
    f = lambda L: sum(1 <= r["first_success"] <= 250 for r in L)
    tot[0] += f(r0); tot[1] += len(r0); tot_all[0] += f(al); tot_all[1] += len(al)
    print(f"   {t:28s} r0 {f(r0):3d}/{len(r0):<3d} = {f(r0)/max(1,len(r0)):.2f}   all-attempts {f(al)}/{len(al)} = {f(al)/max(1,len(al)):.2f}   published {PUB[t]:.2f}")
print(f"   OVERALL r0 {tot[0]}/{tot[1]} = {tot[0]/max(1,tot[1]):.3f}; all attempts {tot_all[0]/max(1,tot_all[1]):.3f}; published 0.734 (task mean {sum(PUB.values())/8:.3f})")
print("(d) seed bands / (task, seed) disjointness")
pairs = {}
for d in ["g0", "g1", "g2/hold", "g2/nohold", "stoch", "verify", "coll/train", "coll/val", "coll/test"]:
    L = load(d); S = {(r["task"], r["seed"]) for r in L if "seed" in r}
    pairs[d] = S
    if S: print(f"   {d:12s} n={len(S):5d} seed range {min(s for _, s in S)}-{max(s for _, s in S)}")
names = list(pairs)
bad = [(a, b, len(pairs[a] & pairs[b])) for i, a in enumerate(names) for b in names[i + 1:] if pairs[a] & pairs[b]]
print("   overlapping (task,seed) pairs between dirs (g2 hold/nohold share seeds on purpose):", bad)
pil = [s for d in ["g0", "g1", "g2/hold", "g2/nohold", "stoch"] for _, s in pairs[d]]
col = [s for d in ["coll/train", "coll/val", "coll/test"] for _, s in pairs[d]]
print("   pilot seeds min/max", min(pil), max(pil), "; collection seeds min/max", min(col) if col else None, max(col) if col else None, "; collection seeds inside 4.0M-4.99M:", sum(4_000_000 <= s < 5_000_000 for s in col))
