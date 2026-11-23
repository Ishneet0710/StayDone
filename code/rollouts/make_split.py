"""Split the 700-instance clean LIBERO-Plus subset 50/50 into train-rollout and held-out-eval instances.

Stratified by LIBERO-10 base task (each base task contributes half its instances to each side, odd counts give the
extra one to train), fixed seed 20261121, done once BEFORE any Q training. Also writes the frozen-FastWAM held-out
baseline from the existing clean run (results/liberoplus_clean; same protocol: clean prompt, init state 0, seed 42,
10 flow steps, 700-step cap).

  python scripts/make_split.py  ->  data/splits/liberoplus_split.json
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

QP = Path("/mnt/nas/ishneet/qplan")
BASE = [
    "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
    "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
    "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
    "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
    "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
    "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
    "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
    "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
    "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove",
    "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
]


def base_of(name: str) -> int:
    hits = [i for i, b in enumerate(BASE) if name.startswith(b + "_") or name == b]
    assert len(hits) == 1, (name, hits)
    return hits[0]


def main():
    rows = []
    for line in (QP / "libero_plus_subset.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        suite, tid, axis, diff, name = line.split(",")
        rows.append(dict(suite=suite, task_id=int(tid), axis=axis, difficulty=int(diff), name=name, base=base_of(name)))
    assert len(rows) == 700 and len({r["task_id"] for r in rows}) == 700
    by_base = defaultdict(list)
    for r in rows:
        by_base[r["base"]].append(r)
    rng = random.Random(20261121)
    train, held = [], []
    for b in sorted(by_base):
        lst = sorted(by_base[b], key=lambda r: r["task_id"])
        rng.shuffle(lst)
        k = (len(lst) + 1) // 2
        train += lst[:k]; held += lst[k:]
    # frozen FastWAM baseline on each side, from the existing clean run
    base_res = {}
    for line in (QP / "results/liberoplus_clean/liberoplus_episodes.jsonl").read_text().splitlines():
        e = json.loads(line)
        base_res[int(e["task_id"])] = bool(e["success"])
    def rate(lst):
        v = [base_res[r["task_id"]] for r in lst if r["task_id"] in base_res]
        return dict(n=len(v), successes=int(sum(v)), rate=sum(v) / max(len(v), 1))
    out = dict(seed=20261121, train=train, heldout=held, base_tasks=BASE,
               frozen_fastwam_clean=dict(train=rate(train), heldout=rate(held)),
               per_base_counts={b: [sum(r["base"] == b for r in train), sum(r["base"] == b for r in held)] for b in range(10)})
    p = QP / "data/splits/liberoplus_split.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("frozen_fastwam_clean", "per_base_counts")}, indent=1))
    axes = defaultdict(lambda: [0, 0])
    for r in train: axes[r["axis"]][0] += 1
    for r in held: axes[r["axis"]][1] += 1
    print("per-axis (train, heldout):", dict(axes))


if __name__ == "__main__":
    main()
