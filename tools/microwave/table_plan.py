"""Can the R1 Pro bend down and set the held cup on a low table? Stances around the table (footprint free in the scan),
hand straight down or level, whole path carry -> over -> set down -> up -> back by continuation IK, whole robot against the
scan mesh. usage: table_plan.py --table coffee|round --out f.json"""
import argparse, json, math, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
import lobby_plan as LP
from lobby_plan import M, SP, R1, RR
TABLES = {"coffee": ((1.26, 2.11), .38), "round": ((-2.47, 5.54), .7446), "round2": ((-3.58, 3.50), .7473)}      # round2: the second white table, next to the plant, with the tissue holder
GRASP_Z = .050                            # tool height above the cup's foot


class Env:
    def __init__(self, c, top):
        P = LP.lobby_cloud(); self.P = P = P[(np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < 2.6) & (P[:, 2] > .05)]
        t = P[(abs(P[:, 2] - top) < .015) & (np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) < .7)]; self.top = float(np.median(t[:, 2])); self.tab = t
        g = np.round(t[:, :2] / .02).astype(int); g = np.unique(g, axis=0) * .02; self.c = g.mean(0); ang = np.arctan2(*(g - self.c).T[::-1]); rad = np.hypot(*(g - self.c).T)
        self.edge = [float(np.percentile(rad[abs(np.angle(np.exp(1j * (ang - a)))) < .2], 97)) if (abs(np.angle(np.exp(1j * (ang - a)))) < .2).any() else 0 for a in np.linspace(-math.pi, math.pi, 24, False)]
        print("table top", round(self.top, 4), "centre", self.c.round(3), "radius by direction", np.round(self.edge, 2).tolist(), flush=True)
        self.k = cKDTree(P); self.k2 = cKDTree(P[P[:, 2] < 1.6][:, :2])
        gx, gy = np.meshgrid(np.linspace(-.40, .25, 14), np.linspace(-.34, .34, 15)); self.fp = np.c_[gx.ravel(), gy.ravel()]
        from pxr import Usd, UsdGeom
        rs = Usd.Stage.Open(M.ROB); xc = UsdGeom.XformCache(); L7 = "right_arm_link7"
        def cl(n, rel):
            p = M.sample(M.tris(rs, rs.GetPrimAtPath("/r1pro/" + n)), 15000)
            if not len(p): return p
            return M.thin((np.c_[p, np.ones(len(p))] @ np.linalg.inv(np.array(xc.GetLocalToWorldTransform(rs.GetPrimAtPath("/r1pro/" + rel)))))[:, :3], .015)
        self.parts = [(n, n, cl(n, n)) for n in ("torso_link1", "torso_link2", "torso_link3", "torso_link4", "right_arm_link2", "right_arm_link3", "right_arm_link4", "right_arm_link5", "right_arm_link6", L7)]
        self.parts += [("hand", L7, np.r_[cl("right_gripper_link", L7), cl("right_realsense_link", L7)]), ("f1", L7, cl("right_gripper_finger_link1", L7) + [0, .03, 0]), ("f2", L7, cl("right_gripper_finger_link2", L7) - [0, .03, 0])]
    def base_free(self, s):
        c, n = math.cos(math.radians(s[2])), math.sin(math.radians(s[2])); q = self.fp @ np.array([[c, n], [-n, c]]) + s[:2]; return float(self.k2.query(q, distance_upper_bound=.3)[0].min())
    def clear(self, ch, q, Tb):
        w = (9., ""); fr, _ = ch.fk_frames(q[None])
        for n, l, P in self.parts:
            if not len(P): continue
            i, Tl = ch.link_frame_index(l); T = Tb @ fr[0, i] @ Tl; d = float(min(self.k.query(P @ T[:3, :3].T + T[:3, 3], distance_upper_bound=.3)[0].min(), .3))
            if d < w[0]: w = (d, n)
        return w


def tool_R(mode, yaw, cam):                # world rotation of the tool; down: yaw = jaw axis, level: yaw = approach
    c, s = math.cos(yaw), math.sin(yaw)
    ap, cl = (np.array([0, 0, -1.]), np.array([c, s, 0.]) * cam) if mode == "down" else (np.array([c, s, 0.]), np.array([-s, c, 0.]) * cam)
    return np.column_stack([np.cross(cl, ap), cl, ap])


def run(env, mode, n_keep=10):
    R1.set_ee("gripper"); sv = RR.Solver(M.URDF); ch = sv.ch; t0 = time.time(); rows = []
    for a in np.radians(np.arange(0, 360, 15)):                      # target: 12 cm inside the edge, on the robot's side
        r = env.edge[int(round((a + math.pi) / (2 * math.pi) * 24)) % 24]
        if r < .2: continue
        for ins in (.10, .16):
            tgt = env.c + (r - ins) * np.array([math.cos(a), math.sin(a)])
            for dist in np.arange(.50, .96, .075):
                for yo in (-30, -15, 0, 15, 30):
                    for lat in (0., .12, .24):                       # target to the robot's right
                        yw = math.degrees(a) + 180 + yo; f = np.array([math.cos(math.radians(yw)), math.sin(math.radians(yw))]); l = np.array([-f[1], f[0]]); s = (*(tgt - dist * f + lat * l), (yw + 180) % 360 - 180); rows.append((s, tgt))
    fr = [env.base_free(r[0]) for r in rows]; rows = [(*r, f) for r, f in zip(rows, fr) if f > .05]; print(f"[{mode}] free stances {len(rows)} of {len(fr)}", flush=True)
    if not rows: return []
    R = [(s, t, f, c, yj, k) for s, t, f in rows for c in ((1, -1) if mode == "level" else (1,)) for yj in ((-90, -60, -120, -30) if mode == "down" else (0, 25, 50)) for k in range(0, len(sv.seeds), 2)]
    seeds = sv.seeds[[r[5] for r in R]]; Ti = np.array([np.linalg.inv(M._T(r[0])) for r in R]); Rw = np.array([tool_R(mode, math.radians(r[0][2] + r[4]), r[3]) for r in R]); tg = np.array([r[1] for r in R]); zt = env.top + GRASP_Z + .008
    def pose(i, idx):                                                 # path from the table up: over it, then back to the carry height next to the body
        n = len(idx); T = np.zeros((n, 4, 4)); T[:, 3, 3] = 1; T[:, :3, :3] = Rw[idx]; T[:, :2, 3] = tg[idx]; T[:, 2, 3] = zt + i * .015; T = Ti[idx] @ T; return T
    idx = np.arange(len(R)); Q = None; H = []; ok = np.ones(len(R), bool); N = max(10, min(45, math.ceil((1.25 - zt) / .015)))       # up to the carry height
    for i in range(N):
        T = pose(i, idx); Qn, pe, re, _ = ch.solve_batch(T[:, :3, 3], T[:, :3, :3], seeds if i == 0 else Q, sv.active, sv.lo, sv.hi, "pose", [], sv.q_rest, sv.P)
        g = (pe < .004) & (re < .04)
        if i: g &= np.abs(Qn - Q).max(1) < .25
        Q = Qn[g]; idx = idx[g]; H = [h[g] for h in H] + [Q]
        if not len(Q): print(f"[{mode}] no path beyond step {i}"); return []
    print(f"[{mode}] {len(R)} rows -> {len(Q)} whole vertical paths, {len({R[i][0] for i in idx})} stances {time.time()-t0:.0f}s", flush=True)
    o = np.random.default_rng(0).permutation(len(idx))[:500]; out = []
    for j in o:
        r = R[idx[j]]; Tb = M._T(r[0]); w = (9., "", 0)
        for i in [i for i in (0, 2, 5, 9, 15, 25, 40) if i < N]:
            c = env.clear(ch, H[i][j], Tb)
            if c[0] < w[0]: w = (*c, i)
            if w[0] < .012: break
        out.append({"mode": mode, "clear": w, "base_free": round(r[2], 3), "stance": [round(float(x), 4) for x in r[0]], "target": r[1].round(4).tolist(), "yaw": r[4], "cam": r[3], "q_table": {n: round(float(x), 5) for n, x in zip(ch.names, H[0][j])}, "q_up": {n: round(float(x), 5) for n, x in zip(ch.names, H[-1][j])}})
    out.sort(key=lambda x: -min(x["clear"][0], .05) - .2 * min(x["base_free"], .15)); print(f"[{mode}] checked {len(out)}; clear > 2 cm: {sum(x['clear'][0] > .02 for x in out)}, > 4 cm: {sum(x['clear'][0] > .04 for x in out)} {time.time()-t0:.0f}s")
    for x in out[:n_keep]: print("  ", mode, "clear", round(x["clear"][0], 3), x["clear"][1:], "base", x["base_free"], x["stance"], "target", x["target"], "yaw", x["yaw"], "torso", [round(v, 2) for k, v in x["q_table"].items() if "torso" in k], flush=True)
    return out[:60]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--table", default="coffee"); ap.add_argument("--out", default=""); a = ap.parse_args(); e = Env(*TABLES[a.table]); R = run(e, "down") + run(e, "level")
    if a.out: json.dump({"table": a.table, "top": e.top, "centre": e.c.tolist(), "edge": e.edge, "cands": R}, open(a.out, "w"))
