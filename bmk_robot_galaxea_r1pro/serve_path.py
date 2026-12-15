"""Hand path of "take the hot drink out of the microwave" (create_bmk template serve_hot_drink) for the R1 Pro's level
right hand: pull the handle, push the door on from the inside, take the cup out, set it on the counter, over the door to
its outside, push it shut.

Front frame of the microwave: origin at its centre, x into the counter, y to the left of somebody standing in front of it,
z world. Hand: approach along +x (yawed by `yaw`), the jaw closes sideways. Numbers: sub-tests of 12-15
(tools/microwave: 12/12 with the appliance bolted down; with 1 cm / 1 deg stance and 1.5 cm cup offsets)."""
from __future__ import annotations

import math

import numpy as np

# front frame; z from the counter top. usd / base_z / door: asset below the assets root, its lowest point below the asset
# origin, the door link. door_in: the door's outer face in front of the hinge axis, door_len: hinge -> free edge
MODELS = {
    "white": {"usd": "simready/objects/usdcraft/8_office_hallway/microwave/asset.usda", "base_z": 0.126,
              "door": "/Microwave/Placement/Model/Links/door", "hinge": [-0.141, 0.216], "handle": [-0.177, -0.129],
              "handle_z": 0.126, "plate_z": 0.035, "top_z": 0.252, "door_len": 0.359, "door_in": 0.0165},
    # the tea-room microwave with the soft latch (15 N instead of 180 N)
    "black": {"usd": "simready/objects/internal/real2sim/microwave_softlatch/asset.usda", "base_z": 0.1315,
              "door": "/Microwave/Model/Links/door", "hinge": [-0.169, 0.222], "handle": [-0.192, -0.1115],
              "handle_z": 0.150, "plate_z": 0.0495, "top_z": 0.271, "door_len": 0.347, "door_in": 0.008},
}
GEO = MODELS["white"]
TH1 = 50.0                # pulled open this far by the handle
TH_OPEN = 100.0           # pushed on to here with the finger
ALPHA = 0.3               # share of the door angle the hand yaws with while pulling
HANDLE_JAW = 0.035        # m per finger at the handle (0.022: a finger ran into the handle when the base stood 0.9 deg off)
CUP_JAW = 0.020           # closed on the cup (two separate finger drives: closing to 0 lets one push the cup aside)
OPEN_JAW = 0.0475
FINGER_HALF, TIP = 0.018, 0.012      # closed fingers: half width, reach beyond the tool point
CUP_H = 0.078
OVER_Z = 0.40             # over the open door: tool height above the counter (door top 0.25)


def rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def front_frame(art_xyz, art_yaw_deg):
    """4x4 world pose of the front frame from the asset pose (asset front = its -y)"""
    a = math.radians(art_yaw_deg + 90.0)
    T = np.eye(4)
    T[:2, :2] = rot2(a)
    T[:2, 3] = art_xyz[:2]
    return T


class W(dict):
    """one waypoint: part, name, p (front frame xy, z above the counter), yaw (deg), door (deg), jaw, v (m/s), run:
    consecutive points of the same run are one smooth motion"""
    __getattr__ = dict.__getitem__


def handle_at(th, g=GEO):
    return np.array(g["hinge"]) + rot2(-math.radians(th)) @ (np.array(g["handle"]) - np.array(g["hinge"]))


def edge_at(th, g=GEO):
    return np.array(g["hinge"]) + rot2(-math.radians(th)) @ np.array([-g["door_in"], -g["door_len"]])


def open_part(alpha=ALPHA, g=GEO):
    hz, o = g["handle_z"], []

    def add(name, xy, z, yaw, door, jaw, v, run=None):
        o.append(W(part="open", name=name, p=[float(xy[0]), float(xy[1]), float(z)], yaw=float(yaw), door=float(door), jaw=jaw, v=v,
                   run=run or name))
    h0 = handle_at(0, g)
    add("ready", [h0[0] - .243, h0[1]], hz, 0, 0, HANDLE_JAW, .3)
    add("to_handle", h0, hz, 0, 0, HANDLE_JAW, .10)
    add("grip_handle", h0, hz, 0, 0, 0.0, .1)
    for th in np.arange(5, TH1 + .1, 5):
        add(f"pull{th:.0f}", handle_at(th, g), hz, -alpha * th, th, 0.0, .12, "pull")
    h1, a1 = handle_at(TH1, g), -alpha * TH1
    add("let_go", h1, hz, a1, TH1, HANDLE_JAW, .1)
    d = rot2(math.radians(a1)) @ np.array([1.0, 0.0])
    add("back_off", h1 - .12 * d, hz, a1, TH1, HANDLE_JAW, .15)
    add("go_inside", [-.60, -.16], hz, 0, TH1, 0.0, .25)
    e = edge_at(TH1, g)
    add("inside", [e[0] + .025, e[1] - .09], hz, 0, TH1, 0.0, .2)
    for th in np.arange(TH1, TH_OPEN + .1, 5):
        e = edge_at(th, g)
        add(f"push{th:.0f}", [e[0] + .025, e[1] - FINGER_HALF], hz, 0, th, 0.0, .12, "push")
    add("clear_door", [e[0] + .025, e[1] - FINGER_HALF - .12], hz, 0, TH_OPEN, 0.0, .2)
    return o


def cup_part(cup_xy, spot_xy, g=GEO):
    """cup_xy: the cup in the microwave, spot_xy: where its axis goes on the counter (both front frame)"""
    o, zc = [], g["plate_z"] + CUP_H * .58
    gx, cy = cup_xy[0] + .010, cup_xy[1]

    def add(name, xy, z, jaw, v):
        o.append(W(part="cup", name=name, p=[float(xy[0]), float(xy[1]), float(z)], yaw=0.0, door=TH_OPEN, jaw=jaw, v=v, run=name))
    sx, sy = spot_xy[0] + .010, spot_xy[1]
    zs = CUP_H * .58 + .006                   # released 6 mm above the counter
    add("to_cup", [-.30, cy], zc, OPEN_JAW, .2)
    add("reach_in", [gx, cy], zc, OPEN_JAW, .10)
    add("grip_cup", [gx, cy], zc, CUP_JAW, .1)
    add("lift", [gx, cy], zc + .025, CUP_JAW, .06)
    add("take_out", [-.40, cy], zc + .025, CUP_JAW, .12)
    add("aside", [-.40, sy], zc + .025, CUP_JAW, .15)
    add("over_spot", [sx, sy], zc + .025, CUP_JAW, .12)
    add("set_down", [sx, sy], zs, CUP_JAW, .05)
    add("let_cup", [sx, sy], zs, OPEN_JAW, .1)
    add("leave_cup", [sx - .16, sy], zs, OPEN_JAW, .10)
    add("up", [sx - .16, sy], OVER_Z, OPEN_JAW, .25)
    return o


def close_part(shut, g=GEO):
    """shut: [[door deg, x, y, yaw deg], ...] tool points with the hand just touching the door's outer face, from the open
    door to the closed one (tools/microwave/lobby_plan.py shut_table: from the real meshes of hand and door)"""
    o, hz = [], g["handle_z"]

    def add(name, xy, z, yaw, door, v, run=None):
        o.append(W(part="close", name=name, p=[float(xy[0]), float(xy[1]), float(z)], yaw=float(yaw), door=float(door), jaw=0.0, v=v,
                   run=run or name))
    th, x, y, yw = shut[0]
    a = math.radians(th)
    n = np.array([-math.cos(a), math.sin(a)])
    start = np.array([x, y]) + n * .05
    add("over_door", start, OVER_Z, yw, th, .25)
    add("down_outside", start, hz, yw, th, .2)
    for th, x, y, yw in shut:
        add(f"shut{th:.0f}", [x, y], hz, yw, th, .12, "shut")
    add("press", [x + .008, y], hz, yw, 0, .04)
    add("off_door", [x - .16, y], hz, yw, 0, .2)
    return o


def tool_T(w, Tf, top, cam):
    """4x4 world pose of the tool (z approach, y closing) at a waypoint; cam +1 / -1: which way the wrist is turned"""
    y = math.radians(w["yaw"])
    ap = np.array([math.cos(y), math.sin(y), 0.0])
    cl = np.array([-math.sin(y), math.cos(y), 0.0]) * cam
    T = np.eye(4)
    T[:3, :3] = Tf[:3, :3] @ np.column_stack([np.cross(cl, ap), cl, ap])
    T[:2, 3] = (Tf @ np.array([w["p"][0], w["p"][1], 0.0, 1.0]))[:2]
    T[2, 3] = top + w["p"][2]
    return T


def dense(ws, step=.01, dstep=3.0):
    """interpolated waypoints (planning): every cm / 3 deg"""
    out = [W(ws[0])]
    for a, b in zip(ws[:-1], ws[1:]):
        pa, pb = np.array(a["p"]), np.array(b["p"])
        n = max(1, math.ceil(max(np.linalg.norm(pb - pa) / step, abs(b["yaw"] - a["yaw"]) / dstep)))
        for i in range(1, n + 1):
            u = i / n
            out.append(W(b, p=list(pa + (pb - pa) * u), yaw=a["yaw"] + (b["yaw"] - a["yaw"]) * u, door=a["door"] + (b["door"] - a["door"]) * u))
    return out
