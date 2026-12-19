"""pour for the R1 Pro: the right gripper holds a round filled container (bottle / glass) around its body, pours it into
a receiver on the same table and stands it back where it was. One search for the s5 plan check (layout poses) and the
oracle (measured poses), so what s5 accepts is the trajectory that runs:

  options     a round source can be held from any side and poured over any point of its rim, so the free choices are the
              approach yaw (base frame), the jaw turned 180 deg about the approach (the same grasp, the wrist at the other
              end of its range) and the pour direction relative to the approach (0 = pure wrist roll)
  knots       the way the executor goes: lift, over the receiver's rim, down beside it (pre-pour), tilt about the lip
              while it walks to the mouth (bmkgen.primitives.pour_lip: the geometry tools/pour_sim_test.py tests),
              hold, the same way back, down onto the table
  walk        continuation IK along the knots, each row seeded from the one before: a reachable keyframe is not a
              reachable trajectory (docs/ROBOT_PLUGINS.md, trap 1)

plan["pour"] = bmkgen.primitives.pour_step(mode="body") + tasks.pour overrides + {src_c, lip_r, mouth_local, receiver}.
12-16 hotel lobby (pour_lobby_r1pro): cola bottle -> coffee cup.

tray (tasks.pour.tray, plan["cup"]): afterwards the filled receiver is taken by its handle from above (s1's provided top
grasp) and set down on the tray, level all the way (search_cup; the hand only moves straight and turns about the vertical).
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from bmkgen.primitives import (POUR_FLOW_DEG, POUR_FLOW_STEP_DEG, POUR_RIM_V_CLEAR_M, POUR_STEP_DEG, pour_lip)

from . import r1pro as R1
from . import r1pro_reach as RR

YAWS = (0, 15, -15, 30, -30, 45, 60, 75)      # approach yaw in the base frame (right arm: from the right = positive)
DIRS = (0, 15, -15, 30, -30, 45, -45)         # pour direction off "pure wrist roll to the left"
GRASP_ZF = 0.5                                # grasp height / source height (r1pro_gripper.grasp_rule, side)
PRE_BACK_M = 0.15                             # pre-grasp back along the approach (r1pro_gripper TYPES pre_back_m)
PRE_UP_M = 0.0                                # level: the open jaw slides past the bottle's shoulder otherwise
LIFT_M = 0.12
STEP_M = 0.01
KNOT_S = 0.1                                  # one tilt knot: the rate pour_sim_test pours at
PUT_ABOVE_M = 0.003                           # the source's bottom this high over the table when it is let go
RETREAT_M = 0.12
POS_TOL_M, ROT_TOL_DEG = 0.006, 2.5           # continuation IK residual a knot may have
MAX_STEP_RAD = 0.35                           # joint step between two knots: more is a branch jump
HAND_CLEAR_M = 0.01                           # gripper / wrist spheres over the table and off the receiver
N_WALK = 10                                   # cheapest options walked in full
TURNS = (0, 20, -20, 40, -40, 60, -60, 90, -90, 120, -120, 150, -150, 180)   # cup turned about the vertical on its way (deg)
CUP_HIGH_M = 0.25                             # the hand comes to the handle from this high above it: over a bottle beside it
CUP_LIFT_M = 0.10
CUP_CLEAR_M = 0.01                            # the carried cup to the standing bottle
ARM_SPHERES = [["right_arm_link5", [0, 0, 0], 0.05], ["right_arm_link6", [0, 0, 0], 0.05]]


def rot(axis, deg: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    a = np.asarray(axis, float)
    return Rotation.from_rotvec(a / np.linalg.norm(a) * math.radians(deg)).as_matrix()


def tilts(pour: dict) -> List[float]:
    """tilt angle per KNOT_S, as primitives._pour / pour_sim_test"""
    out, th, end = [], 0.0, float(pour["tilt_deg"])
    while th < end - 1e-6:
        th = min(end, th + (POUR_FLOW_STEP_DEG if POUR_FLOW_DEG[0] <= th < POUR_FLOW_DEG[1] else POUR_STEP_DEG))
        out.append(th)
    return out


def grasp_frame(yaw_w: float, flip: bool) -> np.ndarray:
    """tool frame (z approach, y closing) of a level approach at world yaw (rad)"""
    ap = np.array([math.cos(yaw_w), math.sin(yaw_w), 0.0])
    cl = np.array([math.sin(yaw_w), -math.cos(yaw_w), 0.0]) * (-1.0 if flip else 1.0)
    return np.column_stack([np.cross(cl, ap), cl, ap])


def T_of(R, p) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, p
    return M


def grasp_pose(plan: dict, To: np.ndarray, yaw_w: float, flip: bool) -> np.ndarray:
    P = plan["pour"]
    bottom = float(To[2, 3]) - float(plan["bottom_offset_m"])
    c = (To @ np.array([P["src_c"][0], P["src_c"][1], 0.0, 1.0]))[:3]
    return T_of(grasp_frame(yaw_w, flip), [c[0], c[1], bottom + GRASP_ZF * float(plan["size_m"][2])])


def pour_knots(plan: dict, T_hand, T_src, T_dst, d) -> dict:
    """world TCP poses of the pour. T_hand / T_src: hand and held source at the same instant (source about upright);
    T_dst: receiver; d: horizontal pour direction (unit)"""
    P = plan["pour"]
    d = np.array([d[0], d[1], 0.0]) / math.hypot(d[0], d[1])
    a = np.cross([0.0, 0.0, 1.0], d)
    Rh, ph = np.asarray(T_hand)[:3, :3], np.asarray(T_hand)[:3, 3]
    up = np.asarray(T_src)[:3, 2]
    R_up = np.eye(3)                                       # first stand the source upright (it may have tipped in the jaw)
    ax = np.cross(up, [0.0, 0.0, 1.0])
    if np.linalg.norm(ax) > 1e-4:
        R_up = rot(ax, math.degrees(math.asin(min(1.0, float(np.linalg.norm(ax))))))
    c_top = (np.asarray(T_src) @ np.array([P["src_c"][0], P["src_c"][1], P["lip_local"][2], 1.0]))[:3]
    off = R_up @ (ph - c_top) - d * float(P["lip_r"])       # hand from the lip point, source upright
    R0 = R_up @ Rh
    m = (np.asarray(T_dst) @ np.array([*P["mouth_local"], 1.0]))[:3]
    T = m + np.array([0.0, 0.0, float(P["clear"])]) - d * float(P.get("lip_back", 0.0))

    def hand(lip, th):
        Rt = rot(a, th) if th else np.eye(3)
        return T_of(Rt @ R0, lip + Rt @ off)
    pre_l = pour_lip(P, T, d, 0.0)
    lift = max(0.0, float(P["src_h"]) + POUR_RIM_V_CLEAR_M - float(P["clear"]) - float(P.get("pre_up", 0.0)))
    return {"over": hand(pre_l + [0, 0, lift], 0.0), "pre": hand(pre_l, 0.0),
            "tilt": [hand(pour_lip(P, T, d, th), th) for th in tilts(P)], "R_up": R_up}


def segment(A, B) -> List[np.ndarray]:
    """poses every STEP_M / 3 deg from A (excluded) to B"""
    from scipy.spatial.transform import Rotation, Slerp
    A, B = np.asarray(A, float), np.asarray(B, float)
    dist = float(np.linalg.norm(B[:3, 3] - A[:3, 3]))
    ang = math.degrees(Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude())
    n = max(1, int(math.ceil(max(dist / STEP_M, ang / 3.0))))
    sl = Slerp([0, 1], Rotation.from_matrix([A[:3, :3], B[:3, :3]]))
    return [T_of(sl(k / n).as_matrix(), A[:3, 3] + (B[:3, 3] - A[:3, 3]) * k / n) for k in range(1, n + 1)]


def route(T_from, K: dict) -> List[np.ndarray]:
    """way points from the lifted hand to the pre-pour pose: up to the over height in place, across, down"""
    up = np.array(T_from, float)
    up[2, 3] = max(up[2, 3], K["over"][2, 3])
    up[:3, :3] = K["over"][:3, :3]
    return [np.asarray(T_from, float), up, K["over"], K["pre"]]


class Walker:
    def __init__(self, sv: "RR.Solver", Tb: np.ndarray):
        self.sv, self.ch, self.Tbi = sv, sv.ch, np.linalg.inv(Tb)
        self.worst, self.jump, self.fail = 0.0, 0.0, None

    def go(self, Ts, q: dict, label: str, torso: bool = False) -> Optional[List[dict]]:
        """joint dicts along world poses Ts, seeded from q; None (and self.fail) when a knot cannot be followed"""
        out, joints = [], R1.ARM + (R1.TORSO[:3] if torso else [])
        for i, T in enumerate(Ts):
            qn, pe, re = self.ch.ik(self.Tbi @ T, q0=q, joints=joints, mode="pose", w_rot=0.3, n_seeds=1, q_rest=q)
            st = max(abs(qn[k] - q[k]) for k in joints)
            self.worst, self.jump = max(self.worst, pe), max(self.jump, st)
            if pe > POS_TOL_M or math.degrees(re) > ROT_TOL_DEG or st > MAX_STEP_RAD:
                self.fail = {"at": label, "knot": i, "of": len(Ts), "pos_mm": round(pe * 1000, 1),
                             "rot_deg": round(math.degrees(re), 1), "step_rad": round(st, 2)}
                return None
            q = qn
            out.append(qn)
        return out


def hand_gap(sv, q: dict, Tb, support_z: float, dst_xy, dst_r: float, dst_top: float) -> float:
    """smallest gap (m) of the gripper / wrist spheres to the table and to the receiver (a cylinder)"""
    gap = 9.9
    for link, o, r in RR.GRIPPER_SPHERES + ARM_SPHERES:
        c = (np.asarray(Tb) @ sv.ch.link_pose(q, link) @ np.array([*o, 1.0]))[:3]
        gap = min(gap, float(c[2] - r - support_z))
        h = math.hypot(c[0] - dst_xy[0], c[1] - dst_xy[1]) - dst_r
        v = float(c[2] - dst_top)
        gap = min(gap, (math.hypot(max(h, 0.0), max(v, 0.0)) if h > 0 or v > 0 else max(h, v)) - r)
    return gap


def search(sv: "RR.Solver", plan: dict, To, Tdst, Tb, prefer: Optional[dict] = None, only: bool = False) -> dict:
    """best grasp + pour option at base pose Tb: {ok, kind, yaw, flip, dir, Tw (grasp, pre-grasp, lift), q, ...}.
    prefer: {yaw, flip, dir} tried first (s5's choice, for the oracle); only: nothing else"""
    To, Tdst, Tb = (np.asarray(x, float) for x in (To, Tdst, Tb))
    Tbi = np.linalg.inv(Tb)
    P = plan["pour"]
    front = R1.FOOTPRINT_FB[0]
    support = float(To[2, 3]) - float(plan["bottom_offset_m"])
    byaw = math.atan2(Tb[1, 0], Tb[0, 0])
    keys = [(y, f, e) for y in YAWS for f in (False, True) for e in DIRS]
    if prefer:
        p0 = (prefer["yaw"], bool(prefer["flip"]), prefer["dir"])
        keys = [p0] + ([] if only else [k for k in keys if k != p0])
    opts, Ts = [], []
    for yd, fl, e in keys:
        yw = byaw + math.radians(yd)
        Tg = grasp_pose(plan, To, yw, fl)
        Tp = Tg.copy()
        Tp[:3, 3] += -Tg[:3, 2] * PRE_BACK_M + np.array([0, 0, PRE_UP_M])
        Tl = Tg.copy()
        Tl[2, 3] += LIFT_M
        dy = yw + math.radians(90.0 + e)
        K = pour_knots(plan, Tg, To, Tdst, (math.cos(dy), math.sin(dy)))
        key = [Tg, Tp, Tl, K["over"], K["pre"], K["tilt"][len(K["tilt"]) // 2], K["tilt"][-1]]
        opts.append({"yaw": yd, "flip": fl, "dir": e, "Tw": (Tg, Tp, Tl), "K": K})
        Ts += [Tbi @ T for T in key]
    Q, cost, _, _ = sv.solve(Ts, support, front_x=front)
    nk = len(Ts) // len(opts)
    for i, o in enumerate(opts):
        o["cost"] = float(cost[nk * i: nk * i + nk].max())
        o["cost_grasp"] = float(cost[nk * i: nk * i + 3].max())
        o["q"] = sv.ch.dict(Q[nk * i])
    best = min(opts, key=lambda o: o["cost"])
    out = {"model": "r1pro_arm_torso_ik", "template": "pour", "n_options": len(opts), "best_key_cost": round(best["cost"], 4)}
    if min(o["cost_grasp"] for o in opts) > RR.MAX_COST:
        return {**out, "ok": False, "kind": "grasp_reach"}
    cand = [o for o in opts if o["cost"] <= RR.MAX_COST]
    if not cand:
        return {**out, "ok": False, "kind": "pour_reach"}
    first = cand[:1] if prefer and cand[0] is opts[0] else []
    cand = first + sorted([o for o in cand if not first or o is not first[0]],
                          key=lambda o: o["cost"] + 2e-5 * (abs(o["yaw"]) + abs(o["dir"])))
    dxy = (Tdst @ np.array([*P["mouth_local"], 1.0]))[:3]
    fails = []
    for o in cand[:N_WALK]:
        for torso in (False, True):
            w = Walker(sv, Tb)
            r = _walk(w, o, torso)
            if r is None:
                fails.append({k: o[k] for k in ("yaw", "flip", "dir")} | {"torso": torso, **(w.fail or {})})
                continue
            gap = min(hand_gap(sv, q, Tb, support, dxy[:2], float(P["dst_r"]), float(dxy[2])) for q in r[::3] + [r[-1]])
            sink = max(sv.body_low(sv.ch.vec(q), support, front) for q in r[::4] + [r[-1]])
            if gap < HAND_CLEAR_M or sink > 0.0:
                fails.append({k: o[k] for k in ("yaw", "flip", "dir")} | {"torso": torso, "gap_m": round(gap, 3),
                                                                          "sink_m": round(sink, 3)})
                continue
            return {**out, "ok": True, "yaw": o["yaw"], "flip": o["flip"], "dir": o["dir"], "with_torso": torso,
                    "key_cost": round(o["cost"], 4), "walk_mm": round(w.worst * 1000, 1), "max_step_rad": round(w.jump, 3),
                    "gap_m": round(gap, 3), "Tw": o["Tw"], "q": o["q"], "torso_grasp": RR.torso_of(sv, sv.ch.vec(o["q"])),
                    "tried": len(fails) + 1}
    return {**out, "ok": False, "kind": "pour_path", "fails": fails[:6]}


def _walk(w: Walker, o: dict, torso: bool) -> Optional[List[dict]]:
    Tg, Tp, Tl = o["Tw"]
    if w.go(segment(Tg, Tp), o["q"], "approach") is None:
        return None
    rows = w.go(segment(Tg, Tl), o["q"], "lift", torso)
    if rows is None:
        return None
    way = route(Tl, o["K"])
    for k, (A, B) in enumerate(zip(way[:-1], way[1:])):
        s = w.go(segment(A, B), rows[-1], ("up", "over", "down")[k], torso)
        if s is None:
            return None
        rows += s
    prev = o["K"]["pre"]
    for k, T in enumerate(o["K"]["tilt"]):
        s = w.go([prev_mid for prev_mid in segment(prev, T)], rows[-1], f"tilt{k}", torso)
        if s is None:
            return None
        rows += s
        prev = T
    return rows


def cup_knots(plan: dict, T_hand, T_cup, T_tray, turn: float) -> dict:
    """world TCP poses that carry the held cup level from where it is to its spot on the tray, turned by `turn` deg"""
    C = plan["cup"]
    up = np.asarray(T_cup)[:3, 2]
    ax = np.cross(up, [0.0, 0.0, 1.0])
    Ru = rot(ax, math.degrees(math.asin(min(1.0, float(np.linalg.norm(ax)))))) if np.linalg.norm(ax) > 1e-4 else np.eye(3)
    R1_ = rot([0, 0, 1], turn) @ Ru @ np.asarray(T_cup)[:3, :3]
    T_ch = np.linalg.inv(np.asarray(T_cup)) @ np.asarray(T_hand)
    spot = (np.asarray(T_tray) @ np.array([*C["spot"], C["floor_z"] + C["bottom_offset_m"] + PUT_ABOVE_M, 1.0]))[:3]
    down = T_of(R1_, spot) @ T_ch
    over = down.copy()
    over[2, 3] = max(float(T_hand[2, 3]), down[2, 3] + 0.06)
    rise = down.copy()
    rise[2, 3] += CUP_HIGH_M
    return {"over": over, "down": down, "rise": rise, "spot": spot}


def cup_grasp_pose(plan: dict, T_cup, flip: bool) -> np.ndarray:
    C = plan["cup"]
    T_cup = np.asarray(T_cup, float)
    cl = T_cup[:3, :3] @ np.asarray(C["closing"], float) * (-1.0 if flip else 1.0)
    return T_of(RR._frame([0, 0, -1.0], [cl[0], cl[1], 0.0]), (T_cup @ np.array([*C["grasp"], 1.0]))[:3])


def seg_dist(a, b, c) -> float:
    a, b, c = (np.asarray(v, float)[:2] for v in (a, b, c))
    d = b - a
    t = 0.0 if d @ d < 1e-12 else float(np.clip((c - a) @ d / (d @ d), 0, 1))
    return float(np.linalg.norm(a + t * d - c))


def search_cup(sv: "RR.Solver", plan: dict, Tcup, Ttray, Tsrc, Tb, prefer: Optional[dict] = None, skip=()) -> dict:
    """take the cup by its handle from above and set it on the tray, source standing at Tsrc: {ok, kind, flip, turn, Tw
    (high, grasp, lift), q (joints at the high pose)}; skip: (flip, turn) pairs the caller could not reach"""
    Tcup, Ttray, Tsrc, Tb = (np.asarray(x, float) for x in (Tcup, Ttray, Tsrc, Tb))
    Tbi, C, P = np.linalg.inv(Tb), plan["cup"], plan["pour"]
    support = float(Tcup[2, 3]) - float(C["bottom_offset_m"])
    front = R1.FOOTPRINT_FB[0]
    keys = [(f, t) for t in TURNS for f in (False, True) if (f, t) not in skip]
    if prefer and (bool(prefer["flip"]), prefer["turn"]) in keys:
        p0 = (bool(prefer["flip"]), prefer["turn"])
        keys = [p0] + [k for k in keys if k != p0]
    opts, Ts = [], []
    for fl, turn in keys:
        Tg = cup_grasp_pose(plan, Tcup, fl)
        Th, Tl = Tg.copy(), Tg.copy()
        Th[2, 3] += CUP_HIGH_M
        Tl[2, 3] += CUP_LIFT_M
        K = cup_knots(plan, Tl, T_of(Tcup[:3, :3], Tcup[:3, 3] + [0, 0, CUP_LIFT_M]), Ttray, turn)
        opts.append({"flip": fl, "turn": turn, "Tw": (Th, Tg, Tl), "K": K})
        Ts += [Tbi @ T for T in (Th, Tg, Tl, K["over"], K["down"])]
    out = {"template": "pour_tray", "n_options": len(opts)}
    if not opts:
        return {**out, "ok": False, "kind": "cup_grasp"}
    Q, cost, _, _ = sv.solve(Ts, support, front_x=front)
    cost = cost.reshape(len(opts), 5)
    Q = Q.reshape(len(opts), 5, -1)
    for i, o in enumerate(opts):
        o["cost"], o["qs"] = float(cost[i].max()), Q[i]
    out["best_grasp_cost"], out["best_key_cost"] = round(float(cost[:, :3].max(1).min()), 4), round(min(o["cost"] for o in opts), 4)
    if out["best_grasp_cost"] > RR.MAX_COST:
        return {**out, "ok": False, "kind": "cup_grasp"}
    cand = [o for o in opts if o["cost"] <= RR.MAX_COST]
    if not cand:
        return {**out, "ok": False, "kind": "cup_place"}
    src_r = 0.5 * float(max(plan["size_m"][:2]))
    src_top = float(Tsrc[2, 3]) - float(plan["bottom_offset_m"]) + float(plan["size_m"][2])
    fails = []
    for o in cand[:N_WALK]:
        Th, Tg, Tl = o["Tw"]
        K = o["K"]
        carry = seg_dist(Tcup[:3, 3], K["spot"], Tsrc[:3, 3]) - src_r - float(P["dst_r"])
        if carry < CUP_CLEAR_M:
            fails.append({"flip": o["flip"], "turn": o["turn"], "carry_gap_m": round(carry, 3)})
            continue
        for k0, torso in ((1, False), (0, False), (4, False), (1, True)):
            q0 = sv.ch.dict(o["qs"][k0])                # posture (torso) of this key pose, walked to the others
            w = Walker(sv, Tb)
            legs = {0: ((Th, Tg, "down"),), 1: ((Tg, Th, "up"),), 4: ()}[k0]
            rows = None
            if k0 == 4:                                 # from the tray back to the cup: every leg reversed
                r1 = w.go(segment(K["down"], K["over"]), q0, "place", torso)
                r2 = r1 and w.go(segment(K["over"], Tl), r1[-1], "carry", torso)
                r3 = r2 and w.go(segment(Tl, Tg), r2[-1], "lift", torso)
                r4 = r3 and w.go(segment(Tg, Th), r3[-1], "down", torso)
                r5 = r4 and w.go(segment(K["down"], K["rise"]), q0, "rise", torso)
                if r5:
                    rows, q_high = r1 + r2 + r3 + r4 + r5, r4[-1]
            else:
                r1 = w.go(segment(*legs[0][:2]), q0, "down", torso)
                qg = r1 and (r1[-1] if k0 == 0 else q0)
                r3 = r1 and w.go(segment(Tg, Tl), qg, "lift", torso)
                r2 = r3 and w.go(segment(Tl, K["over"]), r3[-1], "carry", torso)
                r4 = r2 and w.go(segment(K["over"], K["down"]), r2[-1], "place", torso)
                r5 = r4 and w.go(segment(K["down"], K["rise"]), r4[-1], "rise", torso)
                if r5:
                    rows, q_high = r1 + r3 + r2 + r4 + r5, (q0 if k0 == 0 else r1[-1])
            if rows is None:
                fails.append({"flip": o["flip"], "turn": o["turn"], "from": k0, **(w.fail or {})})
                continue
            gap = min(hand_gap(sv, q, Tb, support, Tsrc[:2, 3], src_r, src_top) for q in rows[::2] + [rows[-1]])
            sink = max(sv.body_low(sv.ch.vec(q), support, front) for q in rows[::4] + [rows[-1]])
            if gap < HAND_CLEAR_M or sink > 0.0:
                fails.append({"flip": o["flip"], "turn": o["turn"], "from": k0, "gap_m": round(gap, 3), "sink_m": round(sink, 3)})
                continue
            return {**out, "ok": True, "flip": o["flip"], "turn": o["turn"], "key_cost": round(o["cost"], 4), "from": k0,
                    "with_torso": torso, "walk_mm": round(w.worst * 1000, 1), "max_step_rad": round(w.jump, 3),
                    "gap_m": round(gap, 3), "carry_gap_m": round(carry, 3), "Tw": o["Tw"], "q": q_high, "tried": len(fails) + 1}
    return {**out, "ok": False, "kind": "cup_path", "fails": fails[:6]}


def check_cup(urdf_path: str, plan: dict, Tsrc, Tcup, Ttray, jitter_m: float = RR.JITTER_M) -> dict:
    """s5 plan check of the tray part, like check()"""
    sv = RR.Solver(urdf_path)
    st = plan["sites"][0]["stance"]
    c, s = math.cos(math.radians(st[2])), math.sin(math.radians(st[2]))
    r, bad = None, []
    for jx, jy in ((0, 0), (jitter_m, 0), (-jitter_m, 0), (0, jitter_m), (0, -jitter_m)):
        Tb = RR.planar_T(st[0] + c * jx - s * jy, st[1] + s * jx + c * jy, math.radians(st[2]))
        j = search_cup(sv, plan, Tcup, Ttray, Tsrc, Tb, prefer=r)
        j.pop("Tw", None)
        j.pop("q", None)
        if r is None:
            r = j
            if not r["ok"] or jitter_m <= 0:
                return r
        elif not j["ok"]:
            bad.append([jx, jy, j["kind"]])
    r["jitter_bad"] = bad
    return r if len(bad) <= 1 else {**r, "ok": False, "kind": "cup_margin"}


def check(urdf_path: str, plan: dict, To, Tdst, jitter_m: float = RR.JITTER_M) -> dict:
    """s5 plan check: the search at the stance, then the chosen option with the base jitter_m off on each side (one bad
    side tolerated, as r1pro_reach.check)"""
    sv = RR.Solver(urdf_path)
    st = plan["sites"][0]["stance"]
    r = search(sv, plan, To, Tdst, RR.planar_T(st[0], st[1], math.radians(st[2])))
    Tw = r.pop("Tw", None)
    r.pop("q", None)
    if not r["ok"] or jitter_m <= 0:
        return r
    c, s = math.cos(math.radians(st[2])), math.sin(math.radians(st[2]))
    bad = []
    for jx, jy in ((jitter_m, 0), (-jitter_m, 0), (0, jitter_m), (0, -jitter_m)):
        Tb = RR.planar_T(st[0] + c * jx - s * jy, st[1] + s * jx + c * jy, math.radians(st[2]))
        j = search(sv, plan, To, Tdst, Tb, prefer=r)
        if not j["ok"]:
            bad.append([jx, jy, j["kind"]])
    r["jitter_bad"] = bad
    return r if len(bad) <= 1 else {**r, "ok": False, "kind": "grasp_margin"}
