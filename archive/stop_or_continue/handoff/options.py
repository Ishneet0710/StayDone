"""Observable handoff alternatives for a frozen, play-mode ManiFlow queue.

This module only constructs control prefixes. The simulator has to restore the
whole controller, execute the prefix, then query B on the resulting observation.
"""
from dataclasses import dataclass
from math import isfinite

NAMES = ("now", "wait", "finish", "native")
NOW, WAIT, FINISH, NATIVE = range(4)


@dataclass(frozen=True)
class Fork:
    before: int
    remaining: int
    idle: int


def locate(modes, window=5, committed=0):
    """Locate the first scheduled DONE inside the executable portion only.

    'committed' counts controls guaranteed to issue before a new choice
    could take effect. The harness must not delay the original DONE event.
    """
    if window < 1 or committed < 0:
        raise ValueError("bad delay or commitment")
    if len(modes) == 0 or not all(isfinite(float(x)) for x in modes):
        raise ValueError("invalid execution modes")
    j = next((i for i, x in enumerate(modes) if x < -0.5), None)
    if j is None or committed > j:
        return None
    before = max(j - window, committed)
    return Fork(before, j - before, len(modes) - j)


@dataclass(frozen=True)
class Prefix:
    # Original 9-D policy rows. The ninth coordinate is feedback only.
    rows: tuple
    hold_steps: int

    @property
    def delay(self):
        return len(self.rows) + self.hold_steps

    def issue(self, move, read_hold, hold):
        """Simulator callbacks. Sample the hold target ONCE after the prefix.

        read_hold must use settle_hold_action at the actual hold onset.
        move updates mode feedback. Reset play state to 1 at skill change.
        """
        for row in self.rows:
            move(row[:8], row[8])
        if self.hold_steps:
            target = read_hold()
            for _ in range(self.hold_steps):
                hold(target)


def choices(queue, window=5, committed=0):
    """Pass the scheduled portion only, after truncating to the broker horizon."""
    if any(len(row) != 9 for row in queue):
        raise ValueError("expected 7 joints, gripper and mode")
    fork = locate([row[8] for row in queue], window, committed)
    if fork is None:
        return None
    start, r = fork.before, fork.remaining
    rows = tuple(tuple(map(float, row)) for row in queue[start:start + r])
    if not all(isfinite(x) for row in rows for x in row):
        raise ValueError("invalid control")
    return fork, (Prefix((), 0), Prefix((), r), Prefix(rows, 0), Prefix(rows, fork.idle))
