"""Fork one CALVIN grasp into two next skills and compare when to hand over. See README.md for the protocol."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

if __package__:
    from .pilot import LIFT_BUDGET, SETTLE_STEPS, TRANSFER_BUDGET, manifest, prefixes
else:
    from pilot import LIFT_BUDGET, SETTLE_STEPS, TRANSFER_BUDGET, manifest, prefixes

HOLD_STEPS = 30
GOAL = {"stack_block": "stacked", "place_in_drawer": "drawer"}


class Runner:
    """Runs queued policy actions. The proprioceptive input is the last command, as in X-VLA's CALVIN client."""

    def __init__(self, world, policy, to_control, first_proprio):
        self.world, self.policy, self.to_control, self.first_proprio = world, policy, to_control, first_proprio
        self.film = None  # Set to a list to keep every static-camera frame.

    def reset(self, start, seed):
        self.obs = self.world.reset(start, seed)
        self.proprio, self.queue, self.last = self.first_proprio(self.obs), [], None

    def refill(self, text, seed):
        if not self.queue:
            self.queue = list(self.policy.query(self.obs, self.proprio.copy(), text, seed))

    def act(self, row=None):
        """Execute the next queued command, or repeat the given one."""
        if row is None:
            row = self.queue.pop(0)
        self.last = np.asarray(row, dtype=float)
        self.proprio[:10] = self.last[:10]
        self.obs, info = self.world.step(self.to_control(self.last))
        if self.film is not None:
            self.film.append(self.obs["rgb_obs"]["rgb_static"].copy())
        return info

    def save(self):
        return dict(world=self.world.save(), obs=self.obs, proprio=self.proprio.copy(),
                    queue=[r.copy() for r in self.queue], last=self.last.copy())

    def load(self, saved):
        self.world.load(saved["world"])
        self.obs, self.last = saved["obs"], saved["last"].copy()
        self.proprio, self.queue = saved["proprio"].copy(), [r.copy() for r in saved["queue"]]


def lift(run, start, budget):
    """Run the lift until the oracle accepts it. Returns the step, or None if the budget runs out."""
    before = run.world.info()
    for step in range(1, budget + 1):
        run.refill(run.world.text[start["lift"]], 1000 * start["reset_seed"] + step)
        info = run.act()
        if run.world.achieved(start["lift"], before, info):
            return step
    return None


def replay_error(run, saved, steps=5):
    """Largest state difference between two runs of the same commands from the snapshot."""
    states = []
    for _ in range(2):
        run.load(saved)
        rows = (saved["queue"] + [saved["last"]] * steps)[:steps]
        for row in rows:
            run.act(row)
        states.append(run.world.numbers())
    return float(np.abs(states[0] - states[1]).max())


def branch(run, saved, start, destination, count, budget, draw=0):
    """Finish `count` lift commands, then clear the queue and run the next skill from the same grasp."""
    run.load(saved)
    info = run.world.info()
    for _ in range(count):
        info = run.act()
    run.queue = []
    held = run.world.block(start["target"], info)["held"]
    result = dict(destination=destination, prefix=count, held_at_transfer=held, placed_at=None, settled=False)
    if not held:
        return result
    before, query = info, 0
    for step in range(count + 1, budget + 1):
        if not run.queue:
            # The same query index uses the same random draw in every branch of a start.
            run.refill(run.world.text[destination], 1000 * start["reset_seed"] + 500 + 100 * draw + query)
            query += 1
        info = run.act()
        if (run.world.achieved(destination, before, info)
                and run.world.block(start["target"], info)[GOAL[destination]]):
            result["placed_at"] = step
            for _ in range(SETTLE_STEPS):
                info = run.act(run.last)
            result["settled"] = run.world.block(start["target"], info)[GOAL[destination]]
            break
    return result


def hold(run, saved, start, count):
    """Diagnostic only: is the block still held after the prefix and a 30-step hold?"""
    run.load(saved)
    for _ in range(count):
        run.act()
    for _ in range(HOLD_STEPS):
        info = run.act(run.last)
    return bool(run.world.block(start["target"], info)["held"])


def run_start(run, start, lift_budget=LIFT_BUDGET, transfer_budget=TRANSFER_BUDGET, draws=1, on_branch=None):
    """on_branch(result) runs after each branch, for example to save its frames."""
    run.reset(start, start["reset_seed"])
    result = dict(reset_seed=start["reset_seed"], template=start["template"], target=start["target"])
    result["lifted_at"] = lift(run, start, lift_budget)
    if result["lifted_at"] is None:
        return result
    saved = run.save()
    counts = prefixes(len(saved["queue"]))
    result.update(remaining=len(saved["queue"]), rules={str(k): v for k, v in counts.items()},
                  replay_error=replay_error(run, saved), holds={str(c): hold(run, saved, start, c) for c in counts},
                  branches=[])
    for draw in range(draws):
        for destination in start["destinations"]:
            for count in counts:
                if run.film is not None:
                    run.film.clear()
                result["branches"].append(
                    dict(branch(run, saved, start, destination, count, transfer_budget, draw), draw=draw))
                if on_branch:
                    on_branch(result["branches"][-1])
    run.world.drop(saved["world"])
    result["reversal"] = reversal(result["branches"])
    return result


def reversal(branches):
    """Each destination has a winning prefix, and no prefix wins for both."""
    wins = {}
    for b in branches:
        wins.setdefault(b["destination"], set()).update([b["prefix"]] if b["settled"] else [])
    sets = list(wins.values())
    return len(sets) == 2 and all(sets) and not sets[0] & sets[1]


def main():
    from world import World
    from xvla_local import Policy, control, initial_proprio

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Folder with weights/ and xvla-src/")
    p.add_argument("--output", type=Path, required=True, help="JSON lines, one per start. Finished starts are skipped")
    p.add_argument("--starts", type=int, nargs="+", help="Reset seeds. Default: all eight")
    p.add_argument("--lift-budget", type=int, default=LIFT_BUDGET)
    p.add_argument("--transfer-budget", type=int, default=TRANSFER_BUDGET)
    p.add_argument("--draws", type=int, default=1)
    p.add_argument("--film", type=Path, help="Save a GIF of every branch here")
    args = p.parse_args()
    done = set()
    if args.output.exists():
        done = {json.loads(line)["reset_seed"] for line in args.output.read_text().splitlines()}
    run = Runner(World(args.root / "xvla-src"), Policy(args.root, device="cuda"), control, initial_proprio)
    for start in manifest():
        if start["reset_seed"] in done or (args.starts and start["reset_seed"] not in args.starts):
            continue
        began = time.monotonic()
        save = None
        if args.film:
            from PIL import Image

            args.film.mkdir(parents=True, exist_ok=True)
            run.film = []

            def save(b, seed=start["reset_seed"]):
                frames = [Image.fromarray(f) for f in run.film]
                frames[0].save(args.film / f"{seed}-{b['destination']}-{b['prefix']}-{b['draw']}.gif", save_all=True,
                               append_images=frames[1:], duration=50, loop=0)
        result = run_start(run, start, args.lift_budget, args.transfer_budget, args.draws, save)
        result.update(seconds=round(time.monotonic() - began, 1), lift_budget=args.lift_budget,
                      transfer_budget=args.transfer_budget)
        with args.output.open("a") as out:
            out.write(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
