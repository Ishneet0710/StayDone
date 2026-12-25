"""Exercise the pinned upstream broker with synthetic scheduled action tensors.

This checks cadence and prefixes. It does not simulate the task or evaluate a policy.
"""
import os
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
from options import choices, NOW, WAIT, FINISH, NATIVE

# Limit imports to the actual broker and its BasePolicy. The package initializer
# also imports the network server and observation transforms, neither used here.
root = Path(os.environ["TB_ROOT"]).resolve() / "src/toyblocks"
for package, directory in (("toyblocks", root), ("toyblocks.serving", root / "serving")):
    namespace = ModuleType(package)
    namespace.__path__ = [str(directory)]
    sys.modules[package] = namespace

from toyblocks.serving.action_chunk_broker import ActionChunkBroker
from toyblocks.serving.base_policy import BasePolicy


class ScriptedChunk(BasePolicy):
    def __init__(self, length, marker):
        self.calls = []
        self.data = np.zeros((length, 1, 9), dtype=np.float32)
        self.data[:, 0, 0] = np.arange(length)
        self.data[:, 0, 8] = 1.0
        self.data[1:marker:2, 0, 8] = 0  # retraction is executable
        self.data[marker:, 0, 8] = -1

    def infer(self, obs):
        self.calls.append(obs["tick"])
        return {"actions": self.data.copy()}


def check(length, marker, sync):
    mock = ScriptedChunk(length, marker)
    broker = ActionChunkBroker(mock, action_horizon=25, sync=sync)
    period = min(length, 25)
    assert broker.needs_inference_for_env(0)
    trace = [broker.infer({"tick": 0})["actions"][0]]
    # Capture exactly what the real broker cached, before sending row 0 to the arm.
    queued = broker._chunks[0]["actions"][:broker._action_horizon].copy()
    for tick in range(1, period):
        assert not broker.needs_inference_for_env(0)
        trace.append(broker.infer({"tick": tick})["actions"][0])
    assert broker.needs_inference_for_env(0)
    broker.infer({"tick": period})
    assert mock.calls == [0, period]
    np.testing.assert_array_equal(queued, trace)
    proposal = choices(queued)
    if marker >= period:
        assert proposal is None
        return False
    fork, plans = proposal
    assert fork.before + plans[NATIVE].delay == mock.calls[-1]
    assert fork.before + plans[FINISH].delay == marker
    assert plans[NOW].delay == 0
    assert plans[WAIT].delay == plans[FINISH].delay == min(5, marker)
    for k, plan in enumerate(plans):
        events = []
        plan.issue(lambda u, mode: events.append((u[0], mode)),
                   lambda: "hold", events.append)
        moves = [(x[0], x[8]) for x in trace[fork.before:marker]] if k in (FINISH, NATIVE) else []
        assert events == moves + ["hold"] * (plan.delay - len(moves))
    return True


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    for sync in (False, True):
        for length in (50, 13):
            outcomes = [check(length, marker, sync) for marker in range(length + 1)]
            print(f"sync={sync} length={length} cases={len(outcomes)} "
                  f"scheduled={sum(outcomes)} outside_or_absent={outcomes.count(False)}")
    print("Broker cadence and prefix checks passed")
