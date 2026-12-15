"""Offline plan for "open the microwave and take the cup" on the R1 Pro (right arm, own gripper): pull the bow handle to
TH1, let go, push the door on from the inside, reach in level, grip the cup, lift, back out.
World: microwave at the origin of the counter top, its front faces -x, hinge on +y (the robot's left); the robot looks at +x.
Every candidate (base stance x start posture x camera side) is one row of a batched continuation IK; the whole arm is then
checked against the cabinet and the moving door (real meshes). usage: mw_plan.py --out plan.json [--cup dx dy] [--base dx dy dyaw]"""
import argparse, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("BMKGEN_CODE", os.path.join(HERE, "..", "..", "..", "lobby_mw"))
sys.path[:0] = [ROOT, os.path.join(HERE, "..", "..")]
from pxr import Usd, UsdGeom
from scipy.spatial import cKDTree
ASSETS = os.environ.get("ASSETS", "/home/yelin/codes/genie_sim_assets")
MW = ASSETS + "/simready/objects/usdcraft/8_office_hallway/microwave/asset.usda"
ROB = ASSETS + "/robot/galaxea_r1pro/r1pro_gripper.usda"
URDF = ASSETS + "/robot/galaxea_r1pro/r1pro/urdf/r1pro_original_mirror.urdf"
TOP, HALF = 0.898, 0.126                        # counter top, half height of the microwave (origin at its centre)
HINGE = np.array([-0.141, 0.216])
HANDLE = np.array([-0.177, -0.129]); HANDLE_Z = TOP + HALF + 0.0
PLATE_Z = TOP + HALF - 0.091
CUP_H = 0.078
HANDLE_JAW = 0.035                             # 0.022 ran a finger into the handle when the base stood 0.9 deg off (b1_02, b1_04)
CUP_JAW = 0.020                                # the fingers are two separate drives: closing to 0 lets one push the cup 2 cm sideways (r3)
FINGER_HALF = 0.018                            # half width of the closed finger pair near the tips
COUNTER_X0 = -0.281                            # counter front edge: 10 cm in front of the handle
DOOR = "/Microwave/Placement/Model/Links/door"


def own2world(p):                              # microwave frame -> world (rotated -90 deg about z)
    p = np.asarray(p, float)
    return np.stack([p[..., 1], -p[..., 0], p[..., 2] + TOP + HALF], -1)


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def tris(stage, root, skip=()):
    xc, out = UsdGeom.XformCache(), []
    for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputePurpose() == "guide" or any(str(p.GetPath()).startswith(s) for s in skip):
            continue
        g = UsdGeom.Mesh(p); P = np.array(g.GetPointsAttr().Get(), float); M = np.array(xc.GetLocalToWorldTransform(p))
        c, f = np.array(g.GetFaceVertexCountsAttr().Get()), np.array(g.GetFaceVertexIndicesAttr().Get())
        if (c == 3).all():
            T = f.reshape(-1, 3)
        else:
            s = np.r_[0, np.cumsum(c)[:-1]]; T = np.array([[f[a], f[a + k], f[a + k + 1]] for a, n in zip(s, c) for k in range(1, n - 1)])
        out.append((np.c_[P, np.ones(len(P))] @ M)[:, :3][T])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def sample(t, d):
    if not len(t): return np.zeros((0, 3))
    a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    i = np.repeat(np.arange(len(t)), np.clip((a * d).astype(int), 1, 100000)); g = np.random.default_rng(0)
    r, z = np.sqrt(g.random((len(i), 1))), g.random((len(i), 1))
    return (1 - r) * t[i, 0] + r * (1 - z) * t[i, 1] + r * z * t[i, 2]


def thin(p, v):
    return p[np.unique(np.floor(p / v).astype(int), axis=0, return_index=True)[1]] if len(p) else p


def waypoints(cup_xy, th1=50.0, alpha=0.6, pitch=0.0, th_open=100.0):
    """list of (phase, tool xyz, hand yaw deg, door deg, jaw opening m per finger, speed m/s)"""
    W = []
    def h(th):
        a = -math.radians(th); return np.r_[HINGE + (rz(a)[:2, :2] @ (HANDLE - HINGE)), HANDLE_Z]
    W.append(("ready", np.array([-0.42, -0.13, HANDLE_Z]), 0, 0, HANDLE_JAW, .3))
    W.append(("to_handle", h(0), 0, 0, HANDLE_JAW, .10))
    W.append(("grip_handle", h(0), 0, 0, .0, .1))
    for th in np.arange(5, th1 + .1, 5): W.append(("pull", h(th), -alpha * th, th, .0, .12))
    W.append(("let_go", h(th1), -alpha * th1, th1, HANDLE_JAW, .1))
    d = np.array([math.cos(math.radians(-alpha * th1)), math.sin(math.radians(-alpha * th1)), 0])
    W.append(("back_off", h(th1) - .12 * d, -alpha * th1, th1, HANDLE_JAW, .15))
    W.append(("go_inside", np.array([-0.60, -0.16, HANDLE_Z]), 0, th1, .0, .25))
    # the finger follows the free edge of the door on its arc, the edge 2.5 cm behind the tool point: further back it
    # hooks on the step between finger and palm, shoves the microwave and drags the door back (12-15, run r1)
    def edge(th):
        a = -math.radians(th); return HINGE + rz(a)[:2, :2] @ np.array([-0.0165, -0.359])
    e0 = edge(th1)
    W.append(("inside", np.array([e0[0] + .025, e0[1] - .09, HANDLE_Z]), 0, th1, .0, .2))
    for th in np.arange(th1, th_open + .1, 5):
        e = edge(th); W.append(("push", np.array([e[0] + .025, e[1] - FINGER_HALF, HANDLE_Z]), 0, th, .0, .12))
    W.append(("clear_door", np.array([W[-1][1][0], W[-1][1][1] - .12, HANDLE_Z]), 0, th_open, .0, .2))
    return W + cup_waypoints(cup_xy, th_open)


def cup_waypoints(cup_xy, th_open=100.0, plate_z=PLATE_Z):
    """tool 1 cm past the cup axis: with the pads short of it the jaw squeezes the round cup away (12-15, run r2)"""
    W, gx = [], cup_xy[0] + .010
    zc = plate_z + CUP_H * .58
    W.append(("to_cup", np.array([-0.30, cup_xy[1], zc]), 0, th_open, .0475, .2))
    W.append(("reach_in", np.array([gx, cup_xy[1], zc]), 0, th_open, .0475, .10))
    W.append(("grip_cup", np.array([gx, cup_xy[1], zc]), 0, th_open, CUP_JAW, .1))
    W.append(("lift", np.array([gx, cup_xy[1], zc + .025]), 0, th_open, CUP_JAW, .06))
    W.append(("take_out", np.array([-0.43, cup_xy[1], zc + .025]), 0, th_open, CUP_JAW, .10))
    W.append(("raise", np.array([-0.43, cup_xy[1] - .05, zc + .10]), 0, th_open, CUP_JAW, .15))
    return W


def dense(W, step=.01, dstep=3.0):
    out = [W[0] + (0.0,)]
    for a, b in zip(W[:-1], W[1:]):
        d, w = np.linalg.norm(b[1] - a[1]), abs(b[2] - a[2]); n = max(1, math.ceil(max(d / step, w / dstep)))
        dur = max(d / b[5], w / 60.0, 1.0 if b[4] != a[4] and d < 1e-6 else 0.0)
        for i in range(1, n + 1):
            u = i / n; out.append((b[0], a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u, a[3] + (b[3] - a[3]) * u, a[4] + (b[4] - a[4]) * u if d > 1e-6 else b[4], b[5], dur / n))
    return out


class World:
    def __init__(self):
        st = Usd.Stage.Open(MW); r = st.GetPseudoRoot()
        cab = own2world(sample(tris(st, r, (DOOR,)), 60000)); g = np.mgrid[COUNTER_X0:.3:.01, -.7:.7:.01].reshape(2, -1).T
        cab = np.r_[cab, np.c_[g, np.full(len(g), TOP)]]
        self.cab, self.door = cKDTree(thin(cab, .004)), cKDTree(thin(own2world(sample(tris(st, st.GetPrimAtPath(DOOR)), 60000)), .004))
        rs = Usd.Stage.Open(ROB); xc = UsdGeom.XformCache()
        def cl(n, rel):
            p = sample(tris(rs, rs.GetPrimAtPath("/r1pro/" + n)), 20000); Mi = np.linalg.inv(np.array(xc.GetLocalToWorldTransform(rs.GetPrimAtPath("/r1pro/" + rel))))
            return thin((np.c_[p, np.ones(len(p))] @ Mi)[:, :3], .012) if len(p) else p
        L7 = "right_arm_link7"
        self.parts = [(n, n, cl(n, n)) for n in ("torso_link3", "torso_link4", "right_arm_link2", "right_arm_link3", "right_arm_link4", "right_arm_link5", "right_arm_link6", L7)]
        self.parts += [("hand", L7, np.r_[cl("right_gripper_link", L7), cl("right_realsense_link", L7)]), ("f1", L7, cl("right_gripper_finger_link1", L7)), ("f2", L7, cl("right_gripper_finger_link2", L7))]

    def clear(self, ch, q, Tb, door_deg, jaw, phase):
        """smallest distance (m) of the arm to cabinet / counter and to the door; where"""
        worst = (9.0, ""); a = math.radians(door_deg); Rd = rz(a); fr, _ = ch.fk_frames(q[None])
        for n, l, P in self.parts:
            if not len(P): continue
            i, Tf = ch.link_frame_index(l); T = Tb @ fr[0, i] @ Tf
            if n == "f1": P = P + [0, jaw, 0]
            if n == "f2": P = P - [0, jaw, 0]
            w = P @ T[:3, :3].T + T[:3, 3]
            lo = min(w[:, 2].min() - TOP if w[:, 0].max() > COUNTER_X0 and w[w[:, 0] > COUNTER_X0, 2].min() < TOP else 9, 9)
            d = min(self.cab.query(w, distance_upper_bound=.3)[0].min(), .3)
            if not (n in ("f1", "f2", "hand") and phase in ("to_handle", "grip_handle", "pull", "let_go", "back_off", "push", "clear_door")):
                wd = w.copy(); wd[:, :2] -= HINGE; wd = wd @ Rd.T; wd[:, :2] += HINGE
                d = min(d, self.door.query(wd, distance_upper_bound=.3)[0].min())
            d = min(d, lo)
            if d < worst[0]: worst = (float(d), n)
        return worst


def plan(cup_xy, stances, alphas=(0.6, 0.9, 0.3), th1=50.0, verbose=True, keep=6, world=None):
    from bmk_robot_galaxea_r1pro import r1pro as R1, r1pro_reach as RR
    R1.set_ee("gripper"); sv = RR.Solver(URDF); ch = sv.ch; wd = world or World(); best = None; t0 = time.time()
    for alpha in alphas:
        D = dense(waypoints(cup_xy, th1, alpha)); rows = []
        for si, s in enumerate(stances):
            for sg in (1, -1):
                for k in range(len(sv.seeds)): rows.append((si, sg, k))
        Tb = [np.linalg.inv(_T(s)) for s in stances]
        def targ(i):
            p, y = D[i][1], math.radians(D[i][2]); ap = np.array([math.cos(y), math.sin(y), 0]); cl = np.array([-math.sin(y), math.cos(y), 0])
            return np.array([Tb[si] @ _Tf(RR._frame(ap, cl * sg), p) for si, sg, k in rows])
        T = targ(0); P = sv.P; pr = ch
        Q, pe, re, _ = ch.solve_batch(T[:, :3, 3], T[:, :3, :3], sv.seeds[[r[2] for r in rows]], sv.active, sv.lo, sv.hi, "pose", [], sv.q_rest, P)
        ok = (pe < .003) & (re < .03); rows = [r for r, o in zip(rows, ok) if o]; Q = Q[ok]
        _, u = np.unique(np.round(Q, 1), axis=0, return_index=True); rows = [rows[i] for i in u]; Q = Q[u]
        hist, jump, err = [Q], np.zeros(len(Q)), np.zeros(len(Q)); n0 = len(Q)
        for i in range(1, len(D)):
            T = targ(i); Qn, pe, re, _ = ch.solve_batch(T[:, :3, 3], T[:, :3, :3], Q, sv.active, sv.lo, sv.hi, "pose", [], Q[0] * 0 + sv.q_rest, P)
            j = np.abs(Qn - Q).max(1); jump = np.maximum(jump, j); err = np.maximum(err, pe + .1 * re); Q = Qn; hist.append(Q)
            g = (jump < .22) & (err < .006)
            if not g.any(): break
            rows = [r for r, o in zip(rows, g) if o]; Q = Q[g]; jump = jump[g]; err = err[g]; hist = [h[g] for h in hist]
        if verbose: print(f"[plan] alpha {alpha} start {n0} alive {len(rows) if i == len(D) - 1 and g.any() else 0} stopped at {D[i][0]} ({i}/{len(D)}) {time.time() - t0:.0f}s", flush=True)
        if not (i == len(D) - 1 and g.any()): continue
        order = np.argsort(jump)[:40]
        for r in order:
            w = (9, "", ""); si, sg, _ = rows[r]
            for i in range(0, len(D), 3):
                c = wd.clear(ch, hist[i][r], _T(stances[si]), D[i][3], D[i][4], D[i][0])
                if c[0] < w[0]: w = (c[0], c[1], D[i][0])
                if best and w[0] < best["clear"][0]: break
            if best is None or w[0] > best["clear"][0]:
                best = {"clear": w, "stance": list(map(float, stances[si])), "alpha": alpha, "cam": sg, "jump": float(jump[r]), "err": float(err[r]), "D": D, "Q": np.array([h[r] for h in hist]), "names": list(ch.names)}
                if verbose: print("[plan]   best", w, best["stance"], "cam", sg, "jump", round(best["jump"], 3), f"{time.time() - t0:.0f}s", flush=True)
    return best


def replan_cup(b, Q_now, start, cup_xy, stance, world=None, plate_z=PLATE_Z):
    """after the door: reach for the cup where it is seen now. start = last row of the door part; continuation from Q_now"""
    from bmk_robot_galaxea_r1pro import r1pro as R1, r1pro_reach as RR
    R1.set_ee("gripper"); sv = RR.Solver(URDF); ch = sv.ch; Ti = np.linalg.inv(_T(stance))
    D = dense([("clear_door", np.array(start["tool"]), start["yaw"], start["door"], start["jaw"], .2)] + cup_waypoints(cup_xy, plate_z=plate_z)); q = np.array(Q_now); Q = [q]; jump = err = 0; w = (9, "", "")
    for i in range(1, len(D)):
        y = math.radians(D[i][2]); ap, cl = np.array([math.cos(y), math.sin(y), 0]), np.array([-math.sin(y), math.cos(y), 0])
        T = Ti @ _Tf(RR._frame(ap, cl * b["cam"]), D[i][1]); n, pe, re, _ = ch.solve_batch(T[None, :3, 3], T[None, :3, :3], q[None], sv.active, sv.lo, sv.hi, "pose", [], sv.q_rest, sv.P)
        jump = max(jump, float(np.abs(n[0] - q).max())); err = max(err, float(pe[0] + .1 * re[0])); q = n[0]; Q.append(q)
        if world and i % 3 == 0:
            c = world.clear(ch, q, _T(stance), D[i][3], D[i][4], D[i][0]); w = min(w, (*c, D[i][0]))
    rows = [{"phase": d[0], "tool": np.round(d[1], 4).tolist(), "yaw": d[2], "door": d[3], "jaw": d[4], "dt": d[6]} for d in D]
    return np.array(Q), rows, jump, err, w


def _T(s):
    T = np.eye(4); T[:3, :3] = rz(math.radians(s[2])); T[:2, 3] = s[:2]; return T


def _Tf(R, p):
    T = np.eye(4); T[:3, :3], T[:3, 3] = R, p; return T


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--cup", type=float, nargs=2, default=[-.02, .028]); ap.add_argument("--th1", type=float, default=50)
    ap.add_argument("--stances", default=""); a = ap.parse_args()
    ST = json.loads(a.stances) if a.stances else [(x, y, w) for x in (-.80, -.90, -1.0) for y in (0.0, .12, .24) for w in (0, 15)]
    b = plan(a.cup, ST, th1=a.th1)
    if b is None: print("NO PLAN"); sys.exit(2)
    D = b.pop("D"); b["Q"] = b["Q"].round(5).tolist(); b["cup"] = a.cup; b["rows"] = [{"phase": d[0], "tool": np.round(d[1], 4).tolist(), "yaw": d[2], "door": d[3], "jaw": d[4], "dt": d[6]} for d in D]
    json.dump(b, open(a.out, "w")); print("PLAN", b["clear"], b["stance"], "alpha", b["alpha"], "cam", b["cam"], "seconds", round(sum(d[6] for d in D), 1))
