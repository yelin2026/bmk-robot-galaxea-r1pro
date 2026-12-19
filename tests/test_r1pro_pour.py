"""r1pro_pour: the pour geometry (no Isaac, no robot assets)"""
import math

import numpy as np

from bmk_robot_galaxea_r1pro import r1pro_pour as PO

POUR = {"tilt_deg": 112.0, "descend_deg": 60.0, "clear": 0.12, "pre_up": 0.06, "pre_back": 0.083, "late_drop": 0.10,
        "late_drop_deg": 22, "lip_back": 0.035, "src_h": 0.22, "lip_local": [0.012, 0.0, 0.13], "lip_r": 0.012,
        "src_c": [0.0, 0.0], "mouth_local": [0.0, 0.0, 0.035], "dst_r": 0.046}
PLAN = {"size_m": [0.07, 0.07, 0.22], "bottom_offset_m": 0.09, "pour": POUR}


def _lip(T_hand, T_hand0, To, d):
    """world lip point carried rigidly by the hand"""
    p0 = (To @ [0, 0, 0.13, 1.0])[:3] + np.array([*d, 0.0]) * POUR["lip_r"]
    return (T_hand @ np.linalg.inv(T_hand0) @ np.array([*p0, 1.0]))[:3]


def test_lip_ends_where_the_sweep_aimed():
    To, Td = np.eye(4), np.eye(4)
    To[:3, 3], Td[:3, 3] = [0.5, -0.2, 0.84], [0.55, 0.05, 0.78]
    for yaw, flip in ((0.0, False), (0.5, True)):
        Tg = PO.grasp_pose(PLAN, To, yaw, flip)
        d = (math.cos(yaw + math.pi / 2), math.sin(yaw + math.pi / 2))
        K = PO.pour_knots(PLAN, Tg, To, Td, d)
        assert abs(PO.tilts(POUR)[-1] - 112.0) < 1e-9 and len(K["tilt"]) == len(PO.tilts(POUR))
        want = np.array([0.55, 0.05, 0.78 + 0.035 + 0.12 - 0.10]) - np.array([*d, 0.0]) * 0.035
        assert np.allclose(_lip(K["tilt"][-1], Tg, To, d), want, atol=1e-6)
        up = (K["tilt"][-1] @ np.linalg.inv(Tg) @ [0, 0, 1.0, 0])[:3]      # the source's axis, tilted towards d
        assert abs(math.degrees(math.acos(up[2])) - 112.0) < 1e-6 and up[:2] @ np.array(d) > 0.9


def test_pre_pour_comes_down_from_over_the_rim():
    To, Td = np.eye(4), np.eye(4)
    To[:3, 3], Td[:3, 3] = [0.5, -0.2, 0.84], [0.55, 0.05, 0.78]
    Tg = PO.grasp_pose(PLAN, To, 0.0, False)
    K = PO.pour_knots(PLAN, Tg, To, Td, (0.0, 1.0))
    bottom = K["over"][2, 3] - (Tg[2, 3] - (0.84 - 0.09))
    assert bottom >= 0.78 + 0.035 + 0.009                  # the source's bottom passes over the receiver's rim
    assert np.allclose(K["over"][:2, 3], K["pre"][:2, 3])


def test_flip_is_the_same_grasp():
    A, B = PO.grasp_frame(0.3, False), PO.grasp_frame(0.3, True)
    assert np.allclose(A[:, 2], B[:, 2]) and np.allclose(A[:, 1], -B[:, 1]) and np.linalg.det(B) > 0.999


def test_a_source_tipped_in_the_jaw_is_stood_up_first():
    To, Td = np.eye(4), np.eye(4)
    To[:3, :3] = PO.rot([1, 0, 0], 6.0)
    To[:3, 3], Td[:3, 3] = [0.5, -0.2, 0.96], [0.55, 0.05, 0.78]
    Th = PO.T_of(PO.grasp_frame(0.0, False), [0.5, -0.2, 0.98])
    K = PO.pour_knots(PLAN, Th, To, Td, (0.0, 1.0))
    up = (K["pre"] @ np.linalg.inv(Th) @ To)[:3, 2]
    assert up[2] > 0.99999
