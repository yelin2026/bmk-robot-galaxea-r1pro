"""tool_sweep (TSW) for the R1 Pro: the right hand holds a broom / brush from above and pushes each bit along a straight
line into the dustpan's mouth (the pan is pinned in the task USD). One geometry for the s5 plan check (planned grasp)
and the oracle (measured hand -> tool offset after the lift):

  stroke_poses   world TCP poses of one stroke: pre (above the start), start, end, post (above the end). The hand turns
                 about the vertical by at most 45 deg so that a face of the tool's box is square to the push
                 (bmkgen.primitives.tool_align); the tool's leading face starts PUSH_CLEAR_M behind the bit and stops
                 PUSH_STOP_M short of the goal (bmkgen.primitives.push_points, held-tool case); the tool's bottom runs
                 TOOL_CLEAR_M over the table
  check          s5: grasp (r1pro_reach.plan_grasp) + every stroke's poses (and points along the stroke) by arm + torso IK

12-16 hotel room (room_tidy_r1pro): first R1 Pro template that is not pick / place.
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from bmkgen.primitives import PUSH_ABOVE_M, PUSH_CLEAR_M, PUSH_STOP_M, _flat_ext, tool_align

TOOL_CLEAR_M = 0.004        # broom bottom over the table (G2 TSW-1: 2 mm; a position-controlled arm with no
                            # compliance drags the bristles into the top below that)
RIM_FROM_M, RIM_TO_M = -0.050, -0.012  # the rise over a pan's ramp: from this far before its mouth to this far before it
                            # (12-16 run2: a rise that ended past the mouth left the bristles on the 6 mm lip)
FACE_CLEAR_M = 0.025         # with a face: the tool comes down this far behind the bit
BACK_M = 0.03               # with a rim: the tool backs off the bit this far before it rises (straight up, the bristles
                            # took the chicken bone with them and dropped it on the lip)
STROKE_SAMPLES = 6          # s5: IK points along a stroke (start .. end)
PUT_DOWN_ABOVE_M = 0.01     # tool bottom this high over the table when it is let go


def between(R0, R1, u: float) -> np.ndarray:
    """rotation the fraction u of the way from R0 to R1 (about the axis of R1 R0^T)"""
    D = np.asarray(R1, float) @ np.asarray(R0, float).T
    a = math.acos(max(-1.0, min(1.0, (float(np.trace(D)) - 1.0) / 2.0)))
    if a < 1e-6:
        return np.array(R1, float)
    w = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / (2.0 * math.sin(a))
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return (np.eye(3) + math.sin(a * u) * K + (1.0 - math.cos(a * u)) * K @ K) @ np.asarray(R0, float)


def yaw_of(R) -> float:
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def stroke_poses(T_hand: np.ndarray, T_tool: np.ndarray, tool_size, tool_bottom: float, obj_xy, obj_yaw: float,
                 obj_size, goal_xy, support_z: float, clear: float = TOOL_CLEAR_M, face: Optional[dict] = None,
                 rim: Optional[dict] = None, level: float = 1.0) -> dict:
    """world TCP poses of one sweep stroke. T_hand / T_tool: the hand (TCP) and the held tool (origin = bbox centre,
    tool_bottom = centre height over its bottom) at the same instant; obj_yaw in rad.
    face {push: [x, y], lead: [x, y]} (tool frame): the side of the tool that leads and the point of it that goes behind
    the bit's centre; without it the box face nearest to the push (12-16: that pushed with the broom's END, not its
    bristles). rim {xy, n, rise_m} (world): the pan's mouth and its inward normal; the tool rises by rise_m while its
    lead crosses it, over the pan's ramp. "via": the stroke's poses between start and end (none without a rim)"""
    o = np.asarray(obj_xy, float)[:2]
    g = np.asarray(goal_xy, float)[:2]
    d = g - o
    dist = float(np.linalg.norm(d))
    if dist < 0.02:
        raise ValueError("sweep: the bit is at the goal already")
    d = d / dist
    yaw_t = yaw_of(T_tool[:3, :3])
    if face:                                                 # hand turn about the vertical (rad, -pi .. pi)
        a = math.atan2(d[1], d[0]) - yaw_t - math.atan2(float(face["push"][1]), float(face["push"][0]))
        a = (a + math.pi) % (2 * math.pi) - math.pi
    else:
        a = tool_align(math.degrees(yaw_t), d)               # |a| <= 45 deg
    Rz = rot_z(a)
    if face:
        # the tool level, however it hangs in the hand. 12-16 room_sweep, litter moved by 1 cm: the broom had tilted
        # 8-15 deg in the jaws, one end of the bristles ran 4-5 cm up and passed over the paper ball (4 cm) and the bone
        # level < 1: only that share of the tilt is taken out (the wrist cannot always make the whole correction)
        Rz = between(Rz, rot_z(yaw_t + a) @ T_tool[:3, :3].T, level)
    R_hand = Rz @ T_hand[:3, :3]
    off = Rz @ (T_tool[:3, 3] - T_hand[:3, 3])               # tool centre from the TCP after the turn
    if face:
        lead = off[:2] + (rot_z(yaw_t + a)[:2, :2] @ np.asarray(face["lead"], float)[:2])
    else:
        lead = off[:2] + d * _flat_ext(tool_size, yaw_t + a, d)  # leading face centre from the TCP
    h = _flat_ext(obj_size, obj_yaw, d)
    c0 = o - d * (h + (FACE_CLEAR_M if face else PUSH_CLEAR_M))
    c1 = g - d * (h + PUSH_STOP_M)
    R_t = Rz @ T_tool[:3, :3]                                # the tool's lowest corner under its origin, as it is held
    hx, hy = float(tool_size[0]) / 2, float(tool_size[1]) / 2
    low = max(float(R_t[2, 2] * tool_bottom - R_t[2, 0] * sx * hx - R_t[2, 1] * sy * hy) for sx in (-1, 1) for sy in (-1, 1)) \
        if face else float(tool_bottom)
    dz = low - float(off[2])                                 # TCP over the tool's lowest point
    z = float(support_z) + float(clear) + dz

    def T(xy, zz):
        M = np.eye(4)
        M[:3, :3] = R_hand
        M[:3, 3] = [xy[0], xy[1], zz]
        return M

    a0, a1 = c0 - lead, c1 - lead
    via, z1 = [], z
    if rim and float(rim.get("rise_m") or 0.0) > 0.0:
        n, m = np.asarray(rim["n"], float)[:2], np.asarray(rim["xy"], float)[:2]
        s0, s1, L = float((c0 - m) @ n), float((c1 - m) @ n), float(np.linalg.norm(c1 - c0))
        z1 = z + float(rim["rise_m"]) * min(1.0, max(0.0, (s1 - RIM_FROM_M) / (RIM_TO_M - RIM_FROM_M)))
        for s, zz in ((RIM_FROM_M, z), (RIM_TO_M, z1)):      # lead's depth past the mouth where the rise starts / ends
            u = (s - s0) / (s1 - s0) if s1 > s0 else 2.0
            if 0.02 < u < 0.98:
                via.append(T(a0 + (a1 - a0) * u, zz))
    a2 = a1 - d * (BACK_M if rim else 0.0)
    return {"pre": T(a0, z + PUSH_ABOVE_M), "start": T(a0, z), "end": T(a1, z1), "post": T(a2, z1 + PUSH_ABOVE_M), "via": via,
            "back": [T(a2, z1)] if rim else [],
            "turn_deg": round(math.degrees(a), 1), "dir": d.tolist(), "length": float(np.linalg.norm(a1 - a0))}


def put_down_pose(T_hand: np.ndarray, T_tool: np.ndarray, tool_bottom: float, T_home: np.ndarray, support_z: float):
    """world TCP pose that sets the held tool down with the hand over T_home (where it was grasped), orientation of
    T_home, the tool's bottom PUT_DOWN_ABOVE_M over the table"""
    dz = float(T_hand[2, 3]) - (float(T_tool[2, 3]) - float(tool_bottom))
    M = np.array(T_home, float)
    M[2, 3] = float(support_z) + PUT_DOWN_ABOVE_M + dz
    return M


def check(urdf_path: str, plan: dict, To: np.ndarray, layout_objs: dict, max_cost: Optional[float] = None) -> dict:
    """s5 plan check of a tool_sweep layout: a grasp of the tool, then every stroke (pre, start .. end sampled, post)
    with the tool held at the planned grasp; detail.kind: no_grasp, grasp_reach, sweep_reach. layout_objs: bit name ->
    (x, y, yaw_rad) at the layout's start"""
    from . import r1pro as R1
    from . import r1pro_reach as RR
    max_cost = RR.MAX_COST if max_cost is None else max_cost
    sv = RR.Solver(urdf_path, plan.get("torso_fix"))
    st = plan["sites"][0]["stance"]
    Tb = RR.planar_T(st[0], st[1], math.radians(st[2]))
    Tbi = np.linalg.inv(Tb)
    front_x = R1.FOOTPRINT_FB[0]
    out = {"model": "r1pro_arm_torso_ik", "max_cost": max_cost, "template": "tool_sweep"}
    best = RR.plan_grasp(sv, plan, To, Tb, front_x, accept=max_cost)
    if best is None:
        return {**out, "ok": False, "kind": "no_grasp"}
    c, o, q, sink = best
    out.update(grasp_cost=round(c, 4), grasp=o["g"], body_sink_m=round(float(sink), 3), torso_grasp=RR.torso_of(sv, q))
    if c > max_cost:
        return {**out, "ok": False, "kind": "grasp_body" if sink > 0 else "grasp_reach"}
    Tg = o["Tw"][0]
    sup = float(plan["support_z"])
    strokes = []
    for s in plan["strokes"]:
        if s.get("with"):            # swept along with another bit; a stroke of its own only when it was missed
            continue
        x, y, yaw = layout_objs[s["obj"]]
        P = stroke_poses(Tg, To, plan["size_m"], plan["bottom_offset_m"], (x, y), yaw, s["size_m"], s["goal"], sup,
                         plan.get("tool_clear_m", TOOL_CLEAR_M), face=s.get("face"), rim=plan.get("rim"))
        Ts = [P["pre"]]
        for k in range(STROKE_SAMPLES):
            M = P["start"].copy()
            M[:3, 3] = P["start"][:3, 3] + (P["end"][:3, 3] - P["start"][:3, 3]) * k / (STROKE_SAMPLES - 1)
            Ts.append(M)
        Ts += P["via"]
        Ts.append(P["post"])
        _Q, cost, pe, re = sv.solve([Tbi @ M for M in Ts], sup, front_x=front_x)
        worst = float(np.max(cost))
        strokes.append({"obj": s["obj"], "turn_deg": P["turn_deg"], "length_m": round(P["length"], 3),
                        "worst_cost": round(worst, 4), "costs": [round(float(v), 4) for v in cost],
                        "start_b": [round(float(v), 3) for v in (Tbi @ P["start"])[:3, 3]],
                        "end_b": [round(float(v), 3) for v in (Tbi @ P["end"])[:3, 3]]})
    out["strokes"] = strokes
    bad = [s for s in strokes if s["worst_cost"] > max_cost]
    return {**out, "ok": not bad, **({"kind": "sweep_reach"} if bad else {})}
