N = 250; H = 375
TASKS = ["lift_pot", "lift_tray", "pack_box", "pick_single_book_from_table", "rotate_valve", "stack_single_book_shelf", "stack_two_blocks", "cube_handover"]
# clause names (value 1 = violated), grasp-type flag, per-task position slice of objpos (None = state-valued object, no metres)
CL = {"lift_pot": [("pot_on_cab1", 0), ("pot_on_cab2", 0), ("pot_too_low", 0), ("pot_rot_bad", 0)],
      "lift_tray": [("left_not_holding", 1), ("right_not_holding", 1), ("tray_on_table", 0)],
      "pack_box": [("flap1_open", 0), ("flap2_open", 0)],
      "pick_single_book_from_table": [("book_below_.77", 0), ("book_on_counter", 0), ("book_on_floor", 0), ("no_gripper_holding", 1)],
      "rotate_valve": [("valve1_unrotated", 0), ("valve2_unrotated", 0)],
      "stack_single_book_shelf": [("book_not_on_shelf", 0), ("gripper_holding", 1)],
      "stack_two_blocks": [("bottom_off_table", 0), ("top_not_on_bottom", 0), ("top_on_table", 0), ("gripper_holding", 1)]}
def viol(task, c):
    """list of (name, is_grasp) for violated clauses"""
    if task == "cube_handover":
        rh, lh, fl, ig = c; rec, giv = (rh, lh) if ig == 1 else (lh, rh)
        return [n for n in [("receiver_not_holding", 1) if not rec else None, ("giver_holding", 1) if giv else None, ("cube_on_floor", 0) if fl else None] if n]
    return [(n, g) for (n, g), v in zip(CL[task], c) if v]
def disp(task, op, a, b):
    if task in ("pack_box", "rotate_valve"): return None
    if task == "stack_two_blocks": return float(max(__import__("numpy").linalg.norm(op[b, i:i+3] - op[a, i:i+3]) for i in (0, 3)))
    return float(__import__("numpy").linalg.norm(op[b] - op[a]))
def runs(s):
    out = []; c = 0
    for i, x in enumerate(list(s) + [0]):
        if x: c += 1
        else:
            if c: out.append((i - c, c))
            c = 0
    return out
def padded(s, H=H):
    import numpy as np
    s = np.asarray(s, np.uint8); return np.concatenate([s, np.zeros(max(0, H - len(s)), np.uint8)])[:H]  # early end (env.fail) = goal lost
