"""The Galaxea R1 Pro's own right parallel gripper (the default end effector of robot.preset r1pro; robot.hand: wuji
switches to the Wuji Hand 2.2, r1pro_hand.py). Same interface as r1pro_hand: grasp types (one: "power", the parallel
jaw), joint targets per type, TCP per type in right_arm_link7, width limits, hook threshold, grasp rule.

Geometry (OmniGibson r1pro_original_mirror.urdf / r1pro.usda): right_gripper_link is fixed to right_arm_link7 at
(-0.0295, 0, -0.16065), no rotation; right_gripper_finger_joint1 / 2 are prismatic along +y / -y, 0 (closed) .. 0.05 m
(open), finger links 3.7 cm below right_gripper_link. TCP (xrobot r1pro.json end_effectors.gripper: 0.065 m along
-z of right_gripper_link) = (-0.0295, 0, -0.22565) in link7; approach = link7 -z, closing = link7 +y.
Robot USD: tools/build_r1pro_wuji.py --ee gripper -> robot/galaxea_r1pro/r1pro_gripper.usda.
"""
from __future__ import annotations

import json
from typing import Dict

FINGER_JOINTS = ("right_gripper_finger_joint1", "right_gripper_finger_joint2")
OPEN_Q, CLOSED_Q = 0.05, 0.0              # m per finger (URDF limits)
# finger position drives baked into r1pro_gripper.usda: the closing force is the drive force limit (a 2-3 cm position
# error saturates it); 60 N per finger with friction 1.0 holds the 0.3-0.5 kg store items
FINGER_KP, FINGER_KD, FINGER_FORCE = 1.0e4, 1.0e2, 60.0
GRIP_JOINT = FINGER_JOINTS[0]
# hook: closed = finger 1 more than GRIP_DELTA below its open (upper) limit 0.05: a 6.5 cm can leaves it at ~0.03
GRIP_DELTA = 0.01
GRIP_OPEN_END = "upper"
LINK7_TO_GRIPPER = (-0.0295, 0.0, -0.16065)
TCP_DEPTH_M = 0.065                       # TCP below right_gripper_link (xrobot r1pro.json end_effectors.gripper)

OPEN = {j: OPEN_Q for j in FINGER_JOINTS}
CLOSED = {j: CLOSED_Q for j in FINGER_JOINTS}

TYPES: Dict[str, dict] = {
    "power": {                               # the parallel jaw (named like the Wuji wrap so plans / oracle are shared)
        "open": OPEN,
        "pre": OPEN,
        "closed": CLOSED,
        "tcp_xyz": [LINK7_TO_GRIPPER[0], LINK7_TO_GRIPPER[1], round(LINK7_TO_GRIPPER[2] - TCP_DEPTH_M, 5)],
        "approach": [0.0, 0.0, -1.0],
        "closing": [0.0, 1.0, 0.0],
        "max_width_m": 0.085,                # 2 x 0.05 m stroke minus pad clearance
        "min_width_m": 0.0,
        "pre_back_m": 0.15,
    },
}
MAX_WIDTH_M = {"power": TYPES["power"]["max_width_m"]}
ROUND_TOL = 0.10          # footprint |x - y| / max(x, y) below this = round (cans, fruit)
TALL_RATIO = 1.3          # round object taller than this x its width -> side grasp (cans); else from the top


def max_width(typ: str = "power") -> float:
    return float(TYPES["power"]["max_width_m"])


def tcp_for_width(typ: str, depth_m: float, width_m: float = 0.0):
    """TCP (object grasp point) in right_arm_link7: the pad centre, whatever the object size"""
    return list(TYPES["power"]["tcp_xyz"])


def choose(width_m: float, height_m: float = 0.0) -> str:
    return "power"


def write_runner_cfg(path: str) -> dict:
    """the runner's hand config (evaluate_sim_bmk configs/r1pro_gripper.json): closure 0..1 between open and closed"""
    cfg = {"grip_joint": GRIP_JOINT, "grip_delta": GRIP_DELTA, "grip_open": GRIP_OPEN_END, "default_type": "power",
           "end_effector": "gripper", "types": {n: {"open": t["open"], "closed": t["closed"]} for n, t in TYPES.items()}}
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)
    return cfg


def grasp_rule(size_m, shape: str = "") -> dict:
    """grasp for an upright object of object-frame size (x, y, z) m (z up), same keys as r1pro_hand.grasp_rule:
    tall round items (cans) from the side, everything else from the top; the jaw closes across the narrowest
    horizontal side; the pads at the grasp centre (zf of the height)"""
    sx, sy, sz = (float(v) for v in size_m)
    rnd = shape == "round" or (shape != "box" and abs(sx - sy) / max(sx, sy, 1e-6) < ROUND_TOL)
    w_ax = 0 if sx <= sy else 1
    width = (sx, sy)[w_ax]
    mode = "side" if (rnd and sz > TALL_RATIO * width) else "top"
    depth_ax = 2 if mode == "top" else 1 - w_ax
    depth = (sx, sy, sz)[depth_ax]
    return {"mode": mode, "type": "power", "width_axis": w_ax, "depth_axis": depth_ax,
            "zf": 0.6 if mode == "top" else 0.5, "width_m": round(width, 4), "depth_m": round(depth, 4), "round": rnd,
            "fits": width <= TYPES["power"]["max_width_m"], "tcp_xyz": [round(v, 5) for v in TYPES["power"]["tcp_xyz"]]}
