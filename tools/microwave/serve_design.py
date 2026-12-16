"""Offline design of "serve the hot drink" in the lobby: level-hand stances from lobby_plan (open + cup, close), the last leg
(hand straight down: cup from the counter -> coffee table) with oracle_chain's continuation path, whole robot against the scan,
the base routes between all stances. usage: serve_design.py open.json close.json tab_coffee.json --out serve.json"""
import argparse, json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
import lobby_plan as LP
from lobby_plan import M, SP, R1, cworld, TOP, MU
import table_plan as TP
from scipy.spatial import cKDTree
os.environ.setdefault("R1PRO_URDF", M.URDF)
from bmk_robot_galaxea_r1pro import oracle_chain as OC
R1.set_ee("gripper"); CUP_H = .078; GZ = .050; MV = .42; CARRY = [.50, -.25, 1.20]
SPOT = cworld(*[float(v) for v in os.environ.get('SPOT_UV', '3.70,.11').split(',')])
def box_pts():
    u = np.arange(MU - .22, MU + .221, .01); v = np.arange(.236, .601, .01); z = np.arange(TOP, TOP + .253, .01); o = []
    for a, b, c in ((u, [v[0]], z), ([u[0], u[-1]], v, z), (u, v, [z[-1]])):
        g = np.array(np.meshgrid(a, b, c, indexing="ij")).reshape(3, -1).T; t = math.radians(LP.MW_TURN); d = (g[:, :2] - [MU, MV]) @ SP.rot2(t).T; o.append(np.c_[cworld(MU, MV) + np.outer(d[:, 0], LP.U) + np.outer(d[:, 1], LP.V), g[:, 2]])
    return np.vstack(o)
class Env(TP.Env):
    def __init__(self):
        self.P = np.r_[LP.lobby_cloud(), box_pts()]; self.P = self.P[(self.P[:, 2] > .05) & (self.P[:, 2] < 2.1)]; P = self.P; self.k = cKDTree(P); self.k2 = cKDTree(P[P[:, 2] < 1.6][:, :2])
        from pxr import Usd, UsdGeom
        gx, gy = np.meshgrid(np.linspace(-.40, .25, 14), np.linspace(-.34, .34, 15)); self.fp = np.c_[gx.ravel(), gy.ravel()]
        rs = Usd.Stage.Open(M.ROB); xc = UsdGeom.XformCache(); L7 = "right_arm_link7"
        def cl(n, rel):
            p = M.sample(M.tris(rs, rs.GetPrimAtPath("/r1pro/" + n)), 15000)
            return p if not len(p) else M.thin((np.c_[p, np.ones(len(p))] @ np.linalg.inv(np.array(xc.GetLocalToWorldTransform(rs.GetPrimAtPath("/r1pro/" + rel)))))[:, :3], .015)
        self.parts = [(n, n, cl(n, n)) for n in ("torso_link1", "torso_link2", "torso_link3", "torso_link4", "right_arm_link2", "right_arm_link3", "right_arm_link4", "right_arm_link5", "right_arm_link6", L7)]
        self.parts += [("hand", L7, np.r_[cl("right_gripper_link", L7), cl("right_realsense_link", L7)]), ("f1", L7, cl("right_gripper_finger_link1", L7) + [0, .04, 0]), ("f2", L7, cl("right_gripper_finger_link2", L7) - [0, .04, 0])]
E_ = None; ROB = None; CH = None
def init():
    global E_, ROB, CH
    from bmk_robot_galaxea_r1pro.oracle_server import Robot
    from bmk_robot_galaxea_r1pro import r1pro_reach as RR
    E_ = Env(); ROB = Robot(); ROB.chain("power"); ROB.sv = RR.Solver(ROB.urdf); CH = ROB.sv.ch
def vec(q): return np.array([q.get(n, ROB.q_rest.get(n, 0.0)) for n in CH.names])
def worst(qs, base, every=4):
    w = (9., "", 0); Tb = M._T(base)
    for i in list(range(0, len(qs), every)) + [len(qs) - 1]:
        c = E_.clear(CH, vec(qs[i]), Tb)
        if c[0] < w[0]: w = (round(c[0], 4), c[1], i)
        if w[0] < .008: break
    return w
def half(job):
    """one half of the leg from READY: ("grasp"|"place", iq, q_ready, stance, world target xy, support z)"""
    kind, iq, q0, st, tgt, z = job; P = OC.Path(ROB, q0, OC.tool(OC.READY, OC.down(OC.JAW0))); Tbi = np.linalg.inv(OC.planar(*st)); p = (Tbi @ np.array([*tgt, z + GZ + (.008 if kind == "place" else 0), 1.0]))[:3]; D = OC.down(OC.JAW0); T = OC.tool(p, D); qs = []
    seq = ((OC.with_z(T, max(OC.READY[2], p[2] + .1)), "above"), (T, "down"), (OC.with_z(T, CARRY[2]), "lift"), (OC.tool(CARRY, D), "carry")) if kind == "grasp" else ((OC.tool(CARRY, D), "carry"), (OC.with_z(T, CARRY[2]), "over"), (T, "set_down"), (OC.with_z(T, max(OC.READY[2], p[2] + .1)), "up"), (OC.tool(OC.READY, D), "home"))
    for X, n in seq:
        r = P.line(X, n)[0]; qs += r
        if P.worst > OC.OK_ERR_M or P.jump > OC.OK_JUMP: return None
    near = max(ROB.self_near(dict(ROB.q_rest, **q)) for q in qs[::8])
    if near > .02: return None
    c = worst(qs, st); return dict(kind=kind, iq=iq, stance=[round(float(v), 4) for v in st], target=[round(float(v), 4) for v in tgt], clear=c, jump=round(P.jump, 3), err=round(P.worst, 4), base=round(E_.base_free(st), 3))
# ---- base routes (x, y, yaw grid)
class Nav:
    S, X0, Y0, N, NY = .04, -3.6, -1.6, 230, 72
    def __init__(self, P):
        from scipy.ndimage import distance_transform_edt
        self.P = P; self.edt = lambda lo, hi: distance_transform_edt(~self.occ(lo, hi)) * self.S; self.D = {"body": self.edt(.05, 1.7), "arm": self.edt(1.02, 1.7)}; self.D["body"][:] = self.D["body"]
        g = lambda a, b, c, d: np.array(np.meshgrid(np.arange(a, b + .001, .05), np.arange(c, d + .001, .05))).reshape(2, -1).T
        self.sh = {"body": g(-.397, .235, -.337, .337), "arm": g(.20, .62, -.40, -.08)}; self.FF = {n: np.full((self.NY, self.N, self.N), 9., np.float32) for n in self.sh}; self.F = None; c = (np.arange(self.N) + .5) * self.S
        for k in range(self.NY):
            a = 2 * math.pi * k / self.NY; R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            for n, sh in self.sh.items():
                for d in sh @ R.T:
                    i = np.clip(((c + d[0]) / self.S).astype(int), 0, self.N - 1); j = np.clip(((c + d[1]) / self.S).astype(int), 0, self.N - 1); self.FF[n][k] = np.minimum(self.FF[n][k], self.D[n][np.ix_(j, i)])
    def occ(self, lo, hi):
        q = self.P[(self.P[:, 2] > lo) & (self.P[:, 2] < hi)]; i = ((q[:, :2] - [self.X0, self.Y0]) / self.S).astype(int); k = ((i >= 0) & (i < self.N)).all(1); H = np.zeros((self.N, self.N), bool); H[i[k, 1], i[k, 0]] = True; return H
    def at(self, q): return float(self.F[int(round(q[2] / 360 * self.NY)) % self.NY, int((q[1] - self.Y0) / self.S), int((q[0] - self.X0) / self.S)])
    def layer(self, arm): self.F = np.minimum(self.FF['body'], self.FF['arm']) if arm else self.FF['body']
    def route(self, A, B, need=.07, wall=None):
        """wall: a heading (deg) the base may not turn through, to force the other way round"""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        fr = self.F > need; cost = 1 + 7 * np.clip((.22 - self.F) / .15, 0, 1); K, J, I = fr.shape; nid = np.arange(K * J * I).reshape(K, J, I); ix = lambda q: (int(round(q[2] / 360 * self.NY)) % self.NY, int((q[1] - self.Y0) / self.S), int((q[0] - self.X0) / self.S)); a, b = ix(A), ix(B)
        if wall is not None: k = int(round(wall / 360 * self.NY)); fr[[(k + z) % self.NY for z in (-1, 0, 1)]] = False
        for q in (a, b): fr[q] = True; fr[q[0], q[1]-1:q[1]+2, q[2]-1:q[2]+2] = True
        r, c, v = [], [], []
        for dk, dj, di, w in ((0, 0, 1, .04), (0, 1, 0, .04), (0, 1, 1, .0566), (0, 1, -1, .0566), (1, 0, 0, .05)):
            sl = lambda n, d: (slice(max(0, -d), n - max(0, d)), slice(max(0, d), n + min(0, d))); n1 = nid; n2 = np.roll(nid, (-dk, -dj, -di), (0, 1, 2)); ok = fr & np.roll(fr, (-dk, -dj, -di), (0, 1, 2))
            if dj: ok[:, -1, :] = False
            if di > 0: ok[:, :, -1] = False
            if di < 0: ok[:, :, 0] = False
            r.append(n1[ok]); c.append(n2[ok]); v.append((w * (cost + np.roll(cost, (-dk, -dj, -di), (0, 1, 2))) / 2)[ok])
        G = coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(K * J * I,) * 2).tocsr(); d, pr = dijkstra(G, directed=False, indices=nid[a], return_predecessors=True); u = nid[b]
        if not np.isfinite(d[u]): return None
        P = []
        while u >= 0: P.append(np.unravel_index(u, fr.shape)); u = pr[u]
        Wp = [[self.X0 + (i + .5) * self.S, self.Y0 + (j + .5) * self.S, k * 360 / self.NY] for k, j, i in P[::-1]]; Wp[0], Wp[-1] = list(A), list(B)
        for i in range(1, len(Wp)): Wp[i][2] = Wp[i-1][2] + (Wp[i][2] - Wp[i-1][2] + 180) % 360 - 180
        def seg(a, b): n = max(2, int(max(math.dist(a[:2], b[:2]) / .02, abs(a[2] - b[2]) / 2.5))); return min(self.at([a[j] + (b[j] - a[j]) * u / n for j in range(3)]) for u in range(n + 1))
        out, i = [Wp[0]], 0
        while i < len(Wp) - 1:
            best = i + 1
            for j in range(len(Wp) - 1, i, -1):
                if j > i + 1 and (math.dist(Wp[i][:2], Wp[j][:2]) > .6 or abs(Wp[i][2] - Wp[j][2]) > 45): continue
                if seg(Wp[i], Wp[j]) >= min(.15, min(self.at(q) for q in Wp[i:j+1])) - .01: best = j; break
            out.append(Wp[best]); i = best
        return {"pts": [[round(float(x), 3) for x in q] for q in out], "clear": round(min(seg(a, b) for a, b in zip(out, out[1:])), 3), "len": round(sum(math.dist(a[:2], b[:2]) for a, b in zip(out, out[1:])), 2)}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("open"); ap.add_argument("close"); ap.add_argument("table"); ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, nargs=3, help="x y yaw (default: a free spot near the hub)"); ap.add_argument("--box", type=float, nargs=4, default=[-9, 9, -9, 9], help="x0 x1 y0 y1: where the base may stand at the table"); a = ap.parse_args(); t0 = time.time(); init()
    op, cl, tb = json.load(open(a.open))["open_cup"], json.load(open(a.close))["close"], json.load(open(a.table)); g = SP.MODELS["white"]; xyz, yaw = LP.mw_pose(MV, g); Tf = SP.front_frame(xyz, yaw); fy = math.degrees(math.atan2(Tf[1, 0], Tf[0, 0]))
    def world(s, back=0.): c, n = math.cos(math.radians(s[2])), math.sin(math.radians(s[2])); p = Tf @ np.array([s[0] - back * 1.0, s[1], 0, 1]); return [float(p[0]), float(p[1]), (s[2] + fy + 180) % 360 - 180]
    qr = OC.ready_q(ROB); print("ready postures", len(qr), "front frame yaw", round(fy, 2), flush=True)
    jobs = []
    for x in np.arange(.46, .80, .06):
        for y in (-.02, -.10, -.18, -.26, -.34):
            for w in (-30, -15, 0, 15):                          # cup at (x, y) in the base frame
                yw = fy + w; c, n = math.cos(math.radians(yw)), math.sin(math.radians(yw)); st = [SPOT[0] - (c * x - n * y), SPOT[1] - (n * x + c * y), yw]
                if E_.base_free(st) > .04: jobs.append(st)
    js = [("grasp", i, q, st, SPOT, TOP) for st in jobs for i, q in enumerate(qr)]
    seen, pl = set(), []
    for c in tb["cands"]:
        if c["mode"] == "down" and c["clear"][0] > .025 and c["base_free"] > .10 and tuple(c["stance"]) not in seen and a.box[0] < c["stance"][0] < a.box[1] and a.box[2] < c["stance"][1] < a.box[3]: seen.add(tuple(c["stance"])); pl.append(c)
    js += [("place", i, q, c["stance"], c["target"], tb["top"]) for c in pl[:40] for i, q in enumerate(qr)]
    print("grasp stances", len(jobs), "place", len(pl[:40]), "jobs", len(js), flush=True)
    with Pool(24, init) as p: R = [r for r in p.imap_unordered(half, js, 4) if r]
    print("solved", len(R), round(time.time() - t0), "s", flush=True); best = None
    for i in range(len(qr)):
        A = sorted((r for r in R if r["iq"] == i and r["kind"] == "grasp"), key=lambda r: -min(r["clear"][0], .05) - .2 * min(r["base"], .12)); B = sorted((r for r in R if r["iq"] == i and r["kind"] == "place"), key=lambda r: -min(r["clear"][0], .05) - .2 * min(r["base"], .25))
        if A and B:
            s = min(A[0]["clear"][0], B[0]["clear"][0], .05) + .2 * min(B[0]["base"], .25); print("ready", i, "grasp", len(A), A[0]["clear"], A[0]["stance"], A[0]["base"], "| place", len(B), B[0]["clear"], B[0]["stance"], B[0]["base"], flush=True)
            if best is None or s > best[0]: best = (s, i, A[0], B[0])
    s, i, A, B = best; q_ready = {k: round(float(qr[i][k]), 5) for k in ROB.arm + ROB.torso}
    S1, S2 = world(op["stance"]), world(cl["stance"]); lerp = lambda p, q, n=14: [[p[j] + ((q[j] - p[j]) if j < 2 else (q[j] - p[j] + 180) % 360 - 180) * u / n for j in range(3)] for u in range(n + 1)]
    hub = [*cworld(3.65, -1.0), fy]; P1 = P2 = P3 = hub; print("base at", [(n, round(E_.base_free(q), 3)) for n, q in (("open", S1), ("close", S2), ("grasp", A["stance"]), ("hub", hub))], flush=True)   # hub: where postures change (clear of counter, armchair and column)
    # posture changes happen backed off; the straight drives in and out with the level-hand postures
    def mix(q0, q1): return [{k: q0[k] + (q1[k] - q0[k]) * u / 40 for k in q_ready} for u in range(41)]
    for n, q0, q1, b in (("ready>open", q_ready, op["q0"], P1), ("cup_end>close", op["q1"], cl["q0"], P2), ("cup_end>close at P1", op["q1"], cl["q0"], P1), ("close_end>ready", cl["q1"], q_ready, P2)): m = mix(q0, q1); print("posture", n, worst(m, b, 2), "self", round(max(ROB.self_near(dict(ROB.q_rest, **q)) for q in m[::2]), 4), flush=True)
    N = Nav(E_.P); rt = {}; N.layer(True); free = [(N.at([x, y, fy]), x, y) for x in np.arange(hub[0] - 1.6, hub[0] + .5, .08) for y in np.arange(hub[1] - 1.6, hub[1] + .1, .08) if math.dist((x, y), hub[:2]) > .8]
    free = sorted((f for f in free if f[0] > .10), key=lambda f: -min(f[0], .25) + .1 * math.dist(f[1:], hub[:2])); start = [round(float(free[0][1]), 3), round(float(free[0][2]), 3), round(fy, 2)]; start = a.start or start; print("start", start, "base", round(E_.base_free(start), 3), "robot", worst([q_ready], start))
    fine = lambda P_: [q for p, r in zip(P_, P_[1:]) for q in lerp(p, r, max(2, int(max(math.dist(p[:2], r[:2]) / .03, abs(p[2] - r[2]) / 4))))]
    for n, x, y, q in (("start>hub", start, hub, q_ready), ("hub>open", hub, S1, op["q0"]), ("open>hub", S1, hub, op["q1"]), ("hub>close", hub, S2, cl["q0"]), ("close>hub", S2, hub, cl["q1"]), ("hub>grasp", hub, A["stance"], q_ready), ("grasp>place", A["stance"], B["stance"], None)):
        N.layer(q is q_ready or q is None); r = rt[n] = next((z for z in (N.route(x, y, nd) for nd in (.14, .11, .08)) if z), None)
        if q is None: P_ = OC.Path(ROB, qr[i], OC.tool(OC.READY, OC.down(OC.JAW0))); P_.line(OC.tool(CARRY, OC.down(OC.JAW0))); q = {k: P_.q[k] for k in P_.keys}
        print("route", n, r and (r["len"], r["pts"]), "| real posture", r and min(worst([q], s_) for s_ in fine(r["pts"])), "base", r and round(min(E_.base_free(s_) for s_ in fine(r["pts"])), 3), flush=True)
    json.dump(dict(mw={"xyz": xyz, "yaw": yaw}, spot=SPOT.tolist(), q_ready=q_ready, start=start, hub=hub, open=dict(stance=S1, q0=op["q0"], cam=op["cam"], front=op["stance"]), close=dict(stance=S2, q0=cl["q0"], cam=cl["cam"], shut=cl["shut"], front=cl["stance"]), grasp=A, place=B, routes=rt), open(a.out, "w"), indent=1); print("saved", a.out, round(time.time() - t0), "s")
