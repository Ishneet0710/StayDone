"""Per-step success clauses for all 8 RoboEval tasks (read-only evaluation of the same checks as each env's _success).
clause_row(env, family) -> (clauses: list[float], objpos: list[float], names: list[str]).
Convention: clause value 1 = clause VIOLATED (blocks success), EXCEPT CubeHandover (raw: right_hold, left_hold, table_contact, init_gripper)."""
import numpy as np

NAMES = {
 "LiftPot": ["pot_on_cabinet1", "pot_on_cabinet2", "pot_too_low", "pot_rotation_bad", "left_not_holding", "right_not_holding"],
 "LiftTray": ["left_not_holding", "right_not_holding", "tray_on_table", "tray_lift_lt_0.05"],
 "StackTwoBlocks": ["bottom_off_table", "top_not_on_bottom", "top_touching_table", "gripper_holding_a_block"],
 "StackSingleBookShelf": ["book_not_on_shelf", "gripper_holding_book"],
 "CubeHandover": ["right_hold", "left_hold", "cube_on_table", "init_gripper(0 none,1 L,2 R)"],
 "PackBox": ["box_not_closed", "right_flap_grasped(info)", "left_flap_grasped(info)"],
 "PickSingleBookFromTable": ["book_below_0.77", "book_on_counter", "book_on_floor", "no_gripper_holding"],
 "RotateValve": ["valve0_rot<=0.1", "valve1_rot<=0.1", "valve0_grasped(info)", "valve1_grasped(info)"],
}
OBJ_CLAUSES = {  # indices of clauses that describe the object leaving the goal (vs. grasp clauses)
 "LiftPot": [0, 1, 2, 3], "LiftTray": [2, 3], "StackTwoBlocks": [0, 1, 2], "StackSingleBookShelf": [0],
 "CubeHandover": [2], "PackBox": [0], "PickSingleBookFromTable": [0, 1, 2], "RotateValve": [0, 1]}
GRASP_CLAUSES = {"LiftPot": [],  # clauses 4,5 informational only: LiftPot success has no grasp clause
 "LiftTray": [0, 1], "StackTwoBlocks": [3], "StackSingleBookShelf": [1],
 "CubeHandover": [], "PackBox": [], "PickSingleBookFromTable": [3], "RotateValve": []}

def clause_row(env, family):
    from roboeval.const import HandSide
    rb = env.robot
    holds = lambda obj, side: bool(rb.is_gripper_holding_object(obj, side))
    pos = lambda o: [float(x) for x in o.body.get_position()]
    f = lambda c: [float(x) for x in c]
    if family == "StackTwoBlocks":
        bl = sorted(env.blocks, key=lambda b: b.body.get_position()[2])
        return f([not bl[0].is_colliding(env.table), not bl[1].is_colliding(bl[0]), bl[1].is_colliding(env.table),
                  any(holds(b, s) for b in env.blocks for s in rb.grippers)]), pos(env.blocks[0]) + pos(env.blocks[1])
    if family == "CubeHandover":
        r, l = holds(env.cube, HandSide.RIGHT), holds(env.cube, HandSide.LEFT)
        ig = env.initial_gripper; ig = 0 if ig is None else (1 if ig == HandSide.LEFT else 2)
        return f([r, l, env.cube.is_colliding(env.table), ig]), pos(env.cube)
    if family == "PickSingleBookFromTable":
        b = env.books[0]
        return f([b.body.get_position()[2] < 0.77, b.is_colliding(env.book_shelf.counter), b.is_colliding(env._floor),
                  not any(holds(b, s) for s in rb.grippers)]), pos(b)
    if family == "LiftPot":
        from pyquaternion import Quaternion
        from roboeval.envs import lift_pot as lp
        p = env.kitchenpot; pz = p.body.get_position()[2]
        up = np.array([0, 0, 1]); right = np.array([0, -1, 0]); ku = Quaternion(p.body.get_quaternion()).rotate(up)
        phi = np.arccos(np.clip(np.dot(ku, right), -1.0, 1.0)); theta = np.arccos(np.clip(np.dot(ku, up), -1.0, 1.0))
        return f([p.is_colliding(env.cabinet_1), p.is_colliding(env.cabinet_2), pz < lp.SUCCESS_HEIGHT,
                  np.abs(phi - np.pi / 2) > lp.SUCCESS_ROT or theta > np.pi / 2,
                  not holds(p, HandSide.LEFT), not holds(p, HandSide.RIGHT)]), pos(p)
    if family == "LiftTray":  # lift_tray.py:130-147
        t = env.breakfast_tray
        return f([not holds(t, HandSide.LEFT), not holds(t, HandSide.RIGHT), t.is_colliding(env.table),
                  (t.body.get_position()[2] - env.init_z_pos) < 0.05]), pos(t)
    if family == "StackSingleBookShelf":  # stack_books.py:92-102
        b = env.books[0]
        return f([not b.is_colliding(env.book_shelf.lower_shelf_body) and not b.is_colliding(env.book_shelf.upper_shelf_body),
                  any(holds(b, s) for s in rb.grippers)]), pos(b)
    if family == "PackBox":  # pack_objects.py:71-76
        st = np.asarray(env.packing_box.get_state(), dtype=np.float64)
        return f([not np.allclose(st, 0, atol=env._TOLERANCE), holds(env.packing_box.flap_1, HandSide.RIGHT),
                  holds(env.packing_box.flap_2, HandSide.LEFT)]), [float(x) for x in st]
    if family == "RotateValve":  # rotate_utility_objects.py:83-90
        s = [float(np.mean(v.get_state())) for v in env.valves]
        return f([s[0] <= 0.10, s[1] <= 0.10, any(holds(env.valves[0].valve, sd) for sd in rb.grippers),
                  any(holds(env.valves[1].valve, sd) for sd in rb.grippers)]), s
    raise ValueError(family)

def success_from_clauses(family, c):
    """Recompute the success predicate from clause values (for verification against the logged env.success)."""
    o = OBJ_CLAUSES[family]; g = GRASP_CLAUSES[family]
    if family == "CubeHandover":
        r, l, tab, ig = c
        return (ig == 1 and r and not l and not tab) or (ig == 2 and l and not r and not tab)
    return not any(c[i] for i in o + g)
