"""Check snapshot and hold mechanics on CPU using saved LIBERO task IDs."""
import importlib.util
import json
import sys
import tarfile
from io import BytesIO
from pathlib import Path

import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs.env_wrapper import ControlEnv


def main():
    spec = importlib.util.spec_from_file_location("collect_hold", sys.argv[1])
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    checked = set()
    with tarfile.open(sys.argv[2]) as archive:
        for member in sorted(archive.getnames()):
            if not member.startswith("rollouts/") or not member.endswith(".npz"):
                continue
            with np.load(BytesIO(archive.extractfile(member).read()), allow_pickle=False) as saved:
                meta = json.loads(str(saved["metadata"]))
                task_id = meta["task_id"]
                if task_id in checked:
                    continue
                action_rng = np.random.default_rng(814 + task_id)
                actions = np.repeat(action_rng.uniform(-0.4, 0.4, size=(104, 7)), 5, axis=0)
                task = suite.get_task(task_id)
                env = ControlEnv(bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
                                 use_camera_obs=False, has_offscreen_renderer=False)
                try:
                    collector.reset_and_warm(env, suite.get_task_init_states(task_id)[meta["attempt"]])
                    checkpoints = {}
                    for i, action in enumerate(actions):
                        _, _, success, _ = env.step(action)
                        if i + 1 in (260, 390, 520):
                            checkpoints[i + 1] = (collector.snapshot(env), bool(success))
                        if i + 1 == 391:
                            next_state = collector.physics_state(env)
                            next_success = bool(success)
                    collector.restore(env, checkpoints[390][0])
                    _, _, success, _ = env.step(actions[390])
                    assert bool(success) == next_success
                    np.testing.assert_allclose(collector.physics_state(env), next_state, rtol=1e-8, atol=1e-9)
                    for stop, (saved_state, expected) in checkpoints.items():
                        outcome = collector.hold_at(env, saved_state, actions[stop - 1], expected, stop)
                        assert len(outcome) == 100
                    checked.add(task_id)
                    print(f"Task {task_id}: exact next-action replay and three holds verified", flush=True)
                finally:
                    env.close()
            if len(checked) >= 5:
                break
    assert len(checked) >= 3


if __name__ == "__main__":
    main()
