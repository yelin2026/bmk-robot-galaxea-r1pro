"""Reference solution for a chain of pick-and-place legs on the Galaxea R1 Pro (plan kind "chain", create_bmk template
tidy_chain): one episode, N objects, each taken at a GIVEN grasp point and set down at a given spot.

Why its own executor (oracle_server.Oracle runs exactly one grasp and one place): the grasp point comes from the plan
(bag handle, cup rim, bottle cap), never from the object's bounding box - r1pro_gripper.grasp_rule would close the jaw on
the bag's 14 cm body. The hand points straight down the whole time, so every arm motion is one continuous tool path
(straight lines + a yaw turn) solved by continuation IK from a single start posture: no branch jumps, no joint-space
swings over the table. The path is solved once offline (`dry_leg`, used by the s5 plan check and to pick the jaw sign of
every leg) and again in the episode from the measured object and base poses (closed loop).

plan = {"kind": "chain", "legs": [leg, ...], "start": [x, y, yaw_deg], "signs": [0|1, ...], "q_ready": {joint: rad}}
leg  = {"obj": name, "grasp": {"pos": [x, y, z] (object frame), "closing": [x, y] (object axis the jaw closes along) |
        null (round: the jaw closes sideways), "open" / "close": m per finger at the release / grasp (default: fully)},
        "grasp_stance": [x, y, yaw], "grasp_route": [[x, y, yaw], ...], "place_stance": ..., "place_route": ...,
        "place": {"xyz": object origin at rest, "yaw_deg": object yaw | null (as held)},
        "carry": [x, y, z] tool point while driving (base frame), "start_xyz" / "start_yaw_deg": s5 object pose}
"""
from __future__ import annotations

import copy
import math
import os

import numpy as np

READY = [0.50, -0.25, 1.15]          # tool point (base frame) with an empty hand: above every table / counter
CARRY = [0.50, -0.25, 1.15]
JAW0 = -math.pi / 2                  # jaw axis at READY. Hand straight down the right wrist only reaches this side: at
# +90 deg the IK misses by 1-9 cm / 4-27 deg everywhere in x .4-.6, y -.25/-.4, z 1.0-1.3 (12-15 scan)
STEP_M, STEP_DEG = 0.01, 3.0
V_FREE, V_HELD, V_NEAR = 0.30, 0.15, 0.10      # tool speed m/s: empty, holding, last centimetres
NEAR_M = 0.12                        # the straight move down / up next to the support runs at V_NEAR
W_HELD = 45.0                        # deg/s wrist turn with an object
CLOSE_S, OPEN_S, WAIT_S = 1.2, 0.8, 0.4
ABOVE_M = 0.008                      # released this far above the support
NAV_V, NAV_V_HELD, NAV_W, NAV_W_HELD = 0.5, 0.2, 60.0, 25.0
HOME_AFTER_M = 0.5                   # the arm goes back to the start posture after the base has left the last spot
OK_ERR_M, OK_JUMP = 0.008, 0.25
SEEDS = [[0.7, -1.4, -0.9, 0.0], [0.45, -0.4, 0.0, 0.0], [1.025, -1.45, -0.47, 0.0], [0.3, -0.6, -0.3, 0.0]]


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def planar(x, y, yaw_deg, z=0.0):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotz(math.radians(yaw_deg)), [x, y, z]
    return T


def down(closing_yaw):
    """tool frame (z approach, y closing) pointing straight down, the jaw closing along closing_yaw (rad)"""
    f, ap = np.array([math.cos(closing_yaw), math.sin(closing_yaw), 0.0]), np.array([0.0, 0.0, -1.0])
    return np.column_stack([np.cross(f, ap), f, ap])


def tool(p, R):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def rotvec(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    a = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(v)
    if n < 1e-9:
        return np.zeros(3) if a < 1e-6 else np.array([0.0, 0.0, a])
    return v / n * a


def rot(v):
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    x, y, z = v / a
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


class Path:
    """continuation IK along tool poses in the base frame; keeps the last joints, the worst error and the largest
    joint step per centimetre (a step above OK_JUMP = the arm flips to another branch)"""

    def __init__(self, rob, q, T, gtype="power"):
        self.rob, self.q, self.T, self.g = rob, dict(q), np.array(T), gtype
        self.worst, self.jump, self.where = 0.0, 0.0, ""
        self.keys = rob.arm + rob.torso

    def line(self, T1, name=""):
        T0, T1 = self.T, np.asarray(T1, float)
        d = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
        rv = rotvec(T0[:3, :3].T @ T1[:3, :3])
        n = max(1, int(math.ceil(max(d / STEP_M, math.degrees(np.linalg.norm(rv)) / STEP_DEG))))
        qs = []
        for i in range(1, n + 1):
            u = i / n
            T = tool(T0[:3, 3] + (T1[:3, 3] - T0[:3, 3]) * u, T0[:3, :3] @ rot(rv * u))
            q, pe, re = self.rob.ik_local(self.g, T, self.q, True)
            j = max(abs(q[k] - self.q[k]) for k in self.keys)
            e = pe + math.radians(re) * 0.1
            if e > self.worst:
                self.worst, self.where = e, name
            if j > self.jump:
                self.jump = j
                if j > OK_JUMP:
                    self.where = name
            self.q = q
            qs.append({k: q[k] for k in self.keys})
        self.T = T1
        return qs, d, math.degrees(float(np.linalg.norm(rv)))


def grasp_tool(leg, T_obj, T_base, sign):
    """tool pose at the grasp (base frame), hand straight down. A round object has no closing axis: sideways"""
    Tbi = np.linalg.inv(T_base)
    p = (Tbi @ T_obj @ np.array([*leg["grasp"]["pos"], 1.0]))[:3]
    c = leg["grasp"].get("closing")
    if c is None:
        return tool(p, down(JAW0))
    else:
        v = (Tbi @ T_obj)[:3, :3] @ np.array([float(c[0]), float(c[1]), 0.0])
        a = math.atan2(v[1], v[0])
    return tool(p, down(a + math.pi * sign))


def place_tool(leg, T_obj_held, T_tool_held, T_base):
    """tool pose (base frame) that sets the held object down upright on its spot; T_*_held in the base frame"""
    Tbi = np.linalg.inv(T_base)
    pl = leg["place"]
    if pl.get("yaw_deg") is None:
        R = T_base[:3, :3] @ T_obj_held[:3, :3]
        yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    else:
        yaw = float(pl["yaw_deg"])
    x, y, z = pl["xyz"]
    Td = Tbi @ planar(x, y, yaw, z + ABOVE_M)
    return Td @ np.linalg.inv(T_obj_held) @ T_tool_held


def with_z(T, z):
    T = np.array(T)
    T[2, 3] = z
    return T


def ready_q(rob, sv_seeds=SEEDS, yaw=JAW0, gtype="power"):
    """postures with the hand at READY, clear of the robot's own body"""
    T = tool(READY, down(yaw))
    out = []
    for t in sv_seeds:
        for j3 in (0.0, 0.8, -0.8):
            seed = dict(rob.q_rest, **dict(zip(rob.torso, t)), right_arm_joint3=j3)
            q, pe, re = rob.ik(gtype, T, seed, n_seeds=2)
            if pe < 0.004 and re < 1.5 and rob.self_near(q) < 1e-3:
                out.append(q)
    return out


def dry_leg(rob, leg, sign, q0, name="leg"):
    """one leg's arm path with the planned poses, from q0 (hand at READY) and back to q0"""
    P = Path(rob, q0, tool(READY, down(JAW0)))
    near = 0.0

    def chk(qs):
        nonlocal near
        for q in qs[::6]:
            near = max(near, rob.self_near(dict(rob.q_rest, **q)))
    Tb = planar(*leg["grasp_stance"])
    To = planar(*leg["start_xyz"][:2], leg["start_yaw_deg"], leg["start_xyz"][2])
    Tg = grasp_tool(leg, To, Tb, sign)
    carry = leg.get("carry") or CARRY
    Tb2 = planar(*leg["place_stance"])
    Tp = place_tool(leg, np.linalg.inv(Tb) @ To, Tg, Tb2)
    for T, n in ((tool(READY, Tg[:3, :3]), "turn"), (with_z(Tg, max(READY[2], Tg[2, 3] + 0.1)), "above"), (Tg, "down"),
                 (with_z(Tg, max(carry[2], Tg[2, 3] + 0.1)), "lift"), (tool(carry, Tp[:3, :3]), "carry"),
                 (with_z(Tp, max(carry[2], Tp[2, 3] + 0.05)), "over"), (Tp, "set_down"),
                 (with_z(Tp, max(READY[2], Tp[2, 3] + 0.1)), "up"), (tool(READY, Tp[:3, :3]), "back"),
                 (tool(READY, down(JAW0)), "home")):
        chk(P.line(T, f"{name}:{n}")[0])
        if P.worst > 0.05 or P.jump > 1.0:
            break
    a = {k: P.q[k] for k in P.keys}
    chk([{k: a[k] + (q0[k] - a[k]) * u / 60 for k in a} for u in range(61)])
    return {"ok": bool(P.worst < OK_ERR_M and P.jump < OK_JUMP and near < 0.02), "worst": round(P.worst, 4),
            "jump": round(P.jump, 3), "near": round(near, 4), "where": P.where}


def solve(rob, plan):
    """start posture + jaw sign of every leg whose whole path has no branch jump; best found when none is clean. The arm
    returns to the start posture after every leg (12-15: the elbow drifted along one leg and the next one then jumped),
    so the legs are independent. A posture in the plan is tried first: the elbow's room next to walls is checked by
    create_bmk projects/hotel_tidy/design_tools, not here"""
    rob.chain("power")
    if rob.sv is None:
        from bmk_robot_galaxea_r1pro import r1pro_reach as RR
        rob.sv = RR.Solver(rob.urdf)
    best = None
    given = plan.get("q_ready")
    qs = ([dict(rob.q_rest, **{k: float(v) for k, v in given.items()})] if given else []) + ready_q(rob)
    key = lambda r: (not r["ok"], r["worst"] + 0.1 * max(0.0, r["jump"] - 0.1) + r["near"])     # noqa: E731
    for q in qs:
        signs, rs = [], []
        for i, leg in enumerate(plan["legs"]):
            c = []
            for s in (0, 1) if leg["grasp"].get("closing") else (0,):
                c.append((dry_leg(rob, leg, s, q, f"leg{i + 1}"), s))
                if c[-1][0]["ok"]:
                    break
            r, s = min(c, key=lambda x: key(x[0]))
            signs.append(s)
            rs.append(r)
        w = max(rs, key=key)
        if best is None or key(w) < key(best[0]):
            best = (w, signs, q, rs)
        if w["ok"]:
            break
    if best is None:
        return {"ok": False, "worst": 9.9, "jump": 0.0, "near": 0.0, "where": "ready pose"}
    return dict(best[0], signs=best[1], legs=best[3], q_ready={k: round(float(best[2][k]), 5) for k in rob.arm + rob.torso})


def jitter(legs, seed):
    """R1PRO_CHAIN_SEED: stances +-1 cm / +-1 deg and grasp points +-4 mm. The simulation is deterministic (12-15: three
    runs agreed to the last digit), so repeating the same episode says nothing about how reliable the solution is"""
    if not seed or not int(seed):
        return legs
    rng = np.random.default_rng(int(seed))
    legs = copy.deepcopy(legs)
    for leg in legs:
        for k in ("grasp_stance", "place_stance"):
            leg[k] = (np.array(leg[k], float) + rng.uniform(-1, 1, 3) * [0.01, 0.01, 1.0]).tolist()
            r = k.replace("stance", "route")
            if leg.get(r):
                leg[r] = leg[r][:-1] + [leg[k]]
        leg["grasp"]["pos"] = (np.array(leg["grasp"]["pos"], float) + rng.uniform(-1, 1, 3) * 0.004).tolist()
    return legs


def make_oracle(Oracle):
    """ChainOracle on top of oracle_server.Oracle (observation helpers, joint rows, base rows, logging)"""
    from bmk_robot_galaxea_r1pro.oracle_server import CTRL_HZ, Robot, wrap_deg

    class ChainOracle(Oracle):
        gen = None
        home = None

        def rows(self, qs, dur):
            keys = sorted(qs[0])
            q0 = {k: self.qcmd.get(k, qs[0][k]) for k in keys}
            seq = [q0] + qs
            n = max(len(qs), int(round(dur * CTRL_HZ)))
            out = []
            for i in range(1, n + 1):
                u = i / n
                u = 3 * u * u - 2 * u ** 3 if len(qs) > 3 else u
                f = u * (len(seq) - 1)
                j = min(int(f), len(seq) - 2)
                out.append([seq[j][k] + (seq[j + 1][k] - seq[j][k]) * (f - j) for k in keys])
            self.qcmd.update(qs[-1])
            return {"joint_names": keys, "q": out}

        def move(self, T1, v, name):
            qs, d, w = self.path.line(T1, name)
            return self.rows(qs, max(0.3, 1.5 * d / v, 1.5 * w / (W_HELD if v <= V_HELD else 90.0)))

        def jaw(self, opening, dur):
            q = {j: float(opening) for j in self.rob.H.FINGER_JOINTS}
            return self.emit_joints(q, speed=10.0, min_s=dur)

        def wait(self, s):
            q = {k: self.qcmd[k] for k in self.rob.arm}
            return {"joint_names": list(q), "q": [list(q.values())] * int(s * CTRL_HZ)}

        def drive(self, obs, stance, route, held):
            """route, then correct until the base stands on the stance"""
            for k in range(4):
                b = obs["base_pose"]
                if k and math.hypot(stance[0] - b[0], stance[1] - b[1]) < 0.01 and abs(wrap_deg(stance[2] - b[2])) < 1.0:
                    break
                rows = self.base_rows(obs, stance, route if k == 0 else None, NAV_V_HELD if held else NAV_V,
                                      NAV_W_HELD if held else NAV_W)
                act = {"base": rows + [rows[-1]] * int(0.6 * CTRL_HZ)}
                if self.home:
                    wait = next((i for i, r in enumerate(rows) if math.hypot(r[0] - b[0], r[1] - b[1]) > HOME_AFTER_M), len(rows))
                    act.update(joint_names=self.home["joint_names"], q=[self.home["hold"]] * wait + self.home["q"])
                    self.home = None
                obs = yield act
            self.log(f"drive: at {np.round(obs['base_pose'], 3).tolist()} for {np.round(stance, 3).tolist()}")
            return obs

        def home_rows(self, q_ready, n):
            """arm rows back to the start posture, played by the next drive once the base is HOME_AFTER_M away (12-15:
            done on the spot, the empty hand turned 90 deg 1 cm above the bottle it had just set down and looked as if it
            twisted it)"""
            keys = self.path.keys
            q0 = [self.qcmd[k] for k in keys]
            out = []
            for a in (self.move(tool(READY, down(JAW0)), V_FREE, n + ":home"), self.emit_joints(q_ready, speed=0.7, min_s=0.5)):
                c = {k: j for j, k in enumerate(a["joint_names"])}
                out += [[r[c[k]] if k in c else self.qcmd[k] for k in keys] for r in a["q"]]
            self.path.q = dict(self.rob.q_rest, **q_ready)
            return {"joint_names": list(keys), "q": out, "hold": q0}

        def tool_b(self, obs):
            return self.rob.fk("power", dict(self.rob.q_rest, **{k: v for k, v in self.qnow(obs).items()
                                                                 if k in self.rob.arm + self.rob.torso}))

        def script(self, obs):
            H = self.rob.H
            legs = self.p["legs"] = jitter(self.p["legs"], os.environ.get("R1PRO_CHAIN_SEED"))
            signs = self.p.get("signs") or [0] * len(legs)
            q_ready = {k: float(v) for k, v in self.p["q_ready"].items()}
            obs = yield self.emit_joints(q_ready, speed=0.7, min_s=2.0)
            self.path = Path(self.rob, dict(self.rob.q_rest, **q_ready), tool(READY, down(JAW0)))
            for i, leg in enumerate(legs):
                self.p["obj"] = leg["obj"]           # oracle_server.Oracle.obj_T / trace
                n = f"leg{i + 1}"
                carry = leg.get("carry") or CARRY
                z_rest = float(self.obj_T(obs)[2, 3])
                for attempt in range(3):
                    self.phase = n + ":to_grasp"
                    obs = yield from self.drive(obs, leg["grasp_stance"], leg.get("grasp_route"), False)
                    obs = yield self.jaw(H.OPEN_Q, 0.3)
                    Tg = grasp_tool(leg, self.obj_T(obs), self.Tbase(obs), signs[i])
                    z_hi = max(READY[2], Tg[2, 3] + 0.1)
                    obs = yield self.move(tool(READY, Tg[:3, :3]), V_FREE, n + ":turn")
                    obs = yield self.move(with_z(Tg, z_hi), V_FREE, n + ":above")
                    self.phase = n + ":grasp"
                    if z_hi - Tg[2, 3] > NEAR_M + 0.02:
                        obs = yield self.move(with_z(Tg, Tg[2, 3] + NEAR_M), V_FREE, n + ":down")
                    Tg = grasp_tool(leg, self.obj_T(obs), self.Tbase(obs), signs[i])
                    obs = yield self.move(Tg, V_NEAR, n + ":down")
                    obs = yield self.wait(WAIT_S)
                    e = np.linalg.norm((self.tool_b(obs) - Tg)[:3, 3])
                    obs = yield self.jaw(float(leg["grasp"].get("close", H.CLOSED_Q)), CLOSE_S)
                    obs = yield self.wait(WAIT_S)
                    self.log(f"{n}: closed on {leg['obj']}, tool {e * 1000:.1f} mm off the grasp point, fingers "
                             f"{[round(self.qnow(obs)[j], 4) for j in H.FINGER_JOINTS]}")
                    obs = yield self.move(with_z(Tg, Tg[2, 3] + NEAR_M), V_NEAR, n + ":lift")
                    up = float(self.obj_T(obs)[2, 3]) - z_rest
                    if up > 0.6 * NEAR_M:
                        break
                    self.log(f"{n}: {leg['obj']} rose only {up:.3f} m, attempt {attempt + 1}")
                    obs = yield self.jaw(H.OPEN_Q, OPEN_S)
                    obs = yield self.move(with_z(Tg, z_hi), V_FREE, n + ":retry_up")
                    obs = yield self.move(tool(READY, Tg[:3, :3]), V_FREE, n + ":retry_back")
                else:
                    self.log(f"{n}: grasp failed 3 times, giving up")
                    return
                self.phase = n + ":carry"
                obs = yield self.move(with_z(Tg, max(carry[2], Tg[2, 3] + NEAR_M)), V_HELD, n + ":lift")
                Tb2 = planar(*leg["place_stance"])
                Tp = place_tool(leg, np.linalg.inv(self.Tbase(obs)) @ self.obj_T(obs), self.tool_b(obs), Tb2)
                # the wrist turns with the object hanging straight: yaw of the place pose, hand straight down
                yw = math.atan2(Tp[1, 1], Tp[0, 1])
                obs = yield self.move(tool(carry, down(yw)), V_HELD, n + ":carry")
                obs = yield from self.drive(obs, leg["place_stance"], leg.get("place_route"), True)
                self.phase = n + ":place"
                for k in range(2):                    # over the spot, then again from the measured pose
                    Tp = place_tool(leg, np.linalg.inv(self.Tbase(obs)) @ self.obj_T(obs), self.tool_b(obs), self.Tbase(obs))
                    obs = yield self.move(with_z(Tp, max(carry[2], Tp[2, 3] + 0.05) if k == 0 else Tp[2, 3] + 0.05),
                                          V_HELD, n + ":over")
                Tp = place_tool(leg, np.linalg.inv(self.Tbase(obs)) @ self.obj_T(obs), self.tool_b(obs), self.Tbase(obs))
                obs = yield self.move(Tp, V_NEAR * 0.6, n + ":set_down")
                obs = yield self.wait(WAIT_S)
                obs = yield self.jaw(float(leg["grasp"].get("open") or H.OPEN_Q), OPEN_S)
                obs = yield self.wait(WAIT_S)
                obs = yield self.move(with_z(Tp, Tp[2, 3] + NEAR_M), V_NEAR, n + ":up")
                z_hi = max(READY[2], Tp[2, 3] + NEAR_M)
                obs = yield self.move(with_z(tool(Tp[:3, 3], down(yw)), z_hi), V_FREE, n + ":up")
                To = self.obj_T(obs)
                self.log(f"{n}: {leg['obj']} placed at {np.round(To[:3, 3], 3).tolist()}, "
                         f"{np.linalg.norm(To[:2, 3] - np.array(leg['place']['xyz'][:2])) * 100:.1f} cm off, tilt "
                         f"{math.degrees(math.acos(max(-1, min(1, To[2, 2])))):.1f} deg; path worst {self.path.worst:.4f} m "
                         f"jump {self.path.jump:.2f} ({self.path.where})")
                obs = yield self.move(tool(READY, down(yw)), V_FREE, n + ":back")
                if leg.get("leave"):                  # straight back out before anything turns
                    obs = yield from self.drive(obs, leg["leave"], None, False)
                if i + 1 < len(legs):                 # every leg starts from the same posture: on the way to it
                    self.home = self.home_rows(q_ready, n)
            self.phase = "done"
            self.log("chain finished")

        def step(self, obs):
            if self.rob is None:
                from bmk_robot_galaxea_r1pro import r1pro as _R1
                _R1.set_ee(self.p.get("end_effector") or "gripper")
                self.rob = Robot()
                self.p["obj"] = self.p["legs"][0]["obj"]
                self.qcmd = {k: v for k, v in self.qnow(obs).items()
                             if k.startswith(("torso_", "right_arm_", "left_arm_", "right_gripper_finger"))}
                self.fk_check(obs)
                if not self.p.get("q_ready"):
                    self.p.update(solve(self.rob, self.p))
                self.log(f"chain {self.p.get('task_id')}: {[x['obj'] for x in self.p['legs']]} signs {self.p.get('signs')}")
                self.gen = self.script(obs)
                return next(self.gen)
            self.trace(obs)
            if self.gen is None:
                return {}
            try:
                return self.gen.send(obs)
            except StopIteration:
                self.gen = None
                return {}

    return ChainOracle
