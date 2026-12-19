"""The R1 Pro's left hand holds an object where it stands (tool_sweep: the dustpan by its handle) while the right hand works.

The torso is shared: whatever it does for the right arm, the left arm's IK follows so that the left TCP stays put in the
world (Left.follow, one continuation step per control row). Both grippers are the same part on mirrored arms, so the left
TCP in left_arm_link7 is the right one's (r1pro.tool_offset). Used by the s5 check, the oracle and the layout search.
12-16 hotel room room_sweep (user: the left hand holds the dustpan, it is no longer pinned in the simulation).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import r1pro as R1

FINGERS = ("left_gripper_finger_joint1", "left_gripper_finger_joint2")
OPEN_Q, CLOSED_Q = 0.05, 0.0
TILTS_DEG = (0.0, 10.0, 20.0, 35.0, 50.0)     # approach leaned towards the robot's left, away from the right arm
ABOVE_M = 0.10                           # pre-grasp this far back along the approach
MAX_POS_M, MAX_ROT_DEG = 0.004, 2.0
SEEDS = [(-1.0, 0.8, 0.0, -1.2, 0.0, 0.0, 0.0), (-0.6, 0.4, 0.0, -1.6, 0.0, 0.3, 0.0), (-0.3, 0.9, -0.6, -1.6, 0.6, 0.0, 0.0),
         (-1.3, 0.3, 0.6, -1.0, -0.6, 0.0, 0.3), (-0.2, 0.3, 0.0, -1.9, 0.0, 0.8, 0.0), (0.2, 0.6, 0.3, -1.9, 0.0, 0.6, 0.0)]
RIGHT_UP = (-0.7, -0.15, 0.0, -1.7, 0.0, 0.0, 0.0)      # right arm while the left one takes the object: up and bent, not out to the side
# spheres for the arm-to-arm gap: link -> (offset in the link, radius)
ARM_SPH = [("link4", (0, 0, 0), 0.065), ("link5", (0, 0, 0), 0.06), ("link5", (0, 0, -0.08), 0.055), ("link6", (0, 0, 0), 0.055),
           ("link7", (-0.0295, 0, -0.12), 0.055), ("link7", (-0.0295, 0.04, -0.16), 0.03), ("link7", (-0.0295, -0.04, -0.16), 0.03),
           ("link7", (-0.0295, 0, -0.215), 0.025)]


class Left:
    def __init__(self, urdf_path: str):
        from bmkgen import kin
        self.U = kin.URDF(urdf_path)
        self.ch = self.U.chain(R1.BASE_LINK, "left_arm_link7", ee_offset=R1.tool_offset(), q_default=dict(R1.TORSO_UPRIGHT))
        self.q: Optional[Dict[str, float]] = None      # left arm joints now

    def ik(self, T_base, torso: Dict[str, float], q_prev: Optional[Dict[str, float]] = None):
        """(left arm joints, position error m, rotation error deg) at this torso; q_prev: continuation from there"""
        out = None
        for s in ([None] if q_prev is not None else SEEDS):
            q0 = {**torso, **(q_prev if s is None else dict(zip(R1.LEFT_ARM, s)))}
            q, pe, re = self.ch.ik(T_base, q0=q0, joints=R1.LEFT_ARM, mode="pose", w_rot=0.3, n_seeds=1, q_rest=q0)
            c = pe + re * 0.1
            if out is None or c < out[0]:
                out = (c, {k: float(q[k]) for k in R1.LEFT_ARM}, float(pe), math.degrees(float(re)))
        return out[1:]

    def spheres(self, q: Dict[str, float]) -> np.ndarray:
        """(k, 4) centres and radii of the left arm in the base frame"""
        return np.array([[*(self.ch.link_pose(q, f"left_arm_{l}") @ np.array([*o, 1.0]))[:3], r] for l, o, r in ARM_SPH])


def grasp_poses(T_obj: np.ndarray, handle: Sequence[float], axis: Sequence[float], Tb: np.ndarray) -> List[dict]:
    """world TCP poses that pinch a horizontal bar at `handle` (object frame), closing across `axis` (the bar's direction,
    object frame): from above, and leaned back along the bar so that the hand stays off what the bar belongs to"""
    p = (T_obj @ np.array([*handle, 1.0]))[:3]
    a = T_obj[:3, :3] @ np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    out = []
    for t in TILTS_DEG:
        z = -math.cos(math.radians(t)) * np.array([0, 0, 1.0]) - math.sin(math.radians(t)) * a     # comes from up and from the bar's far end
        for s in (1.0, -1.0):
            y = s * np.cross([0, 0, 1.0], a)
            T = np.eye(4)
            T[:3, :3] = np.column_stack([np.cross(y, z), y, z])
            T[:3, 3] = p
            Tp = T.copy()
            Tp[:3, 3] -= z * ABOVE_M
            out.append({"tilt": t, "side": s, "T": T, "Tp": Tp})
    return out
