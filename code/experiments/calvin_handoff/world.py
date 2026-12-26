"""CALVIN scene D with seeded resets and in-memory snapshots. Runs on a GPU node."""
import copy
import itertools
from pathlib import Path

import numpy as np

# Reset poses copied from calvin_agent/evaluation/utils.py at the pinned CALVIN revision (MIT License).
ROBOT = np.array([0.02586889, -0.2313129, 0.5712808, 3.09045411, -0.02908596, 1.50013585, 0.07999963, -1.21779124,
                  1.03987629, 2.11978254, -2.34205014, -0.87015899, 1.64119093, 0.55344928, 1.0])
SLIDER = {"slider_left": (-2.40851662e-01, 9.24044687e-02, 4.60990009e-01),
          "slider_right": (7.03416330e-02, 9.24044687e-02, 4.60990009e-01)}
TABLE = ((5.00000896e-02, -1.20000177e-01, 4.59990009e-01), (2.29995412e-01, -1.19995140e-01, 4.59990010e-01))
BLOCKS = ("red_block", "blue_block", "pink_block")


def scene_state(start, seed):
    """Official block poses and yaw range. The seed picks the table slots and yaws, as the official hash does."""
    rng = np.random.RandomState(seed)
    slots = [TABLE[i] for i in rng.permutation(len(TABLE))]
    state = np.zeros(24)
    state[0] = 0.28 if start["slider"] == "left" else 0
    state[1] = 0.22 if start["drawer"] == "open" else 0
    state[3] = 0.088 if int(start["lightbulb"]) else 0
    state[4:6] = int(start["lightbulb"]), int(start["led"])
    for i, block in enumerate(BLOCKS):
        where = start[block]
        state[6 + 6 * i:9 + 6 * i] = SLIDER[where] if where in SLIDER else slots.pop(0)
        state[11 + 6 * i] = rng.uniform(3 * np.pi / 8, 5 * np.pi / 8)
    return state


class World:
    """Simulator operations used by driver.py. Actions are (position, quaternion, gripper) tuples."""

    def __init__(self, xvla_source, use_egl=True):
        import hydra
        from omegaconf import OmegaConf

        root = Path(xvla_source) / "evaluation/calvin/ABC_D/validation"
        config = OmegaConf.load(root / ".hydra/merged_config.yaml")
        del config.cameras["tactile"]  # X-VLA uses the static and gripper cameras only.
        self.env = hydra.utils.instantiate(config.env, show_gui=False, use_vr=False, use_scene_info=True,
                                           use_egl=use_egl)
        self.oracle = hydra.utils.instantiate(OmegaConf.load(root / "new_playtable_tasks.yaml"))
        notes = OmegaConf.load(root / "new_playtable_validation.yaml")
        self.text = {task: notes[task][0].split("\n")[0].replace("\u2019", "'") for task in notes}

    def reset(self, start, seed):
        return self.env.reset(robot_obs=ROBOT.copy(), scene_obs=scene_state(start, seed))

    def step(self, action):
        obs, _, _, info = self.env.step(action)
        return obs, info

    def info(self):
        return self.env.get_info()

    def achieved(self, task, before, after):
        return bool(self.oracle.get_task_info_for_set(before, after, {task}))

    def _switches(self):
        return list(itertools.chain(self.env.scene.buttons, self.env.scene.switches))

    def save(self):
        robot = self.env.robot
        return dict(bullet=self.env.p.saveState(physicsClientId=self.env.cid),
                    robot=copy.deepcopy((robot.gripper_action, robot.target_pos, robot.target_orn)),
                    switches=[(s.state, getattr(s, "prev_is_pressed", None)) for s in self._switches()],
                    lights=[light.state.value for light in self.env.scene.lights])

    def load(self, saved):
        self.env.p.restoreState(stateId=saved["bullet"], physicsClientId=self.env.cid)
        robot = self.env.robot
        robot.gripper_action, robot.target_pos, robot.target_orn = copy.deepcopy(saved["robot"])
        for switch, (state, pressed) in zip(self._switches(), saved["switches"]):
            switch.state = state
            if pressed is not None:
                switch.prev_is_pressed = pressed
        for light, state in zip(self.env.scene.lights, saved["lights"]):
            light.reset(state)

    def drop(self, saved):
        self.env.p.removeState(saved["bullet"], physicsClientId=self.env.cid)

    def numbers(self):
        """Robot and scene state for replay checks."""
        state = self.env.get_state_obs()
        return np.concatenate([state["robot_obs"], state["scene_obs"]])

    def block(self, target, info):
        """Where the named block is: held by the robot alone, resting in the drawer, or stacked on other blocks."""
        scene = info["scene_info"]
        name = "block_" + target.split("_")[0]
        contacts = {(c[2], c[4]) for c in scene["movable_objects"][name]["contacts"]}
        bodies = {uid for uid, _ in contacts}
        others = {o["uid"] for n, o in scene["movable_objects"].items() if n != name}
        robot, table = info["robot_info"]["uid"], scene["fixed_objects"]["table"]
        drawer = (table["uid"], table["links"]["drawer_link"])
        return dict(held=bodies == {robot}, drawer=drawer in contacts and robot not in bodies,
                    stacked=bool(bodies) and bodies <= others)
