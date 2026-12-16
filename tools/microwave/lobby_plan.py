"""Offline search in the lobby: stance, start posture and wrist side for the level-hand part (serve_path), the arm checked
against the scan mesh, the microwave, its moving door and the cup. usage: lobby_plan.py level --mw-v .42 --out f.json"""
import argparse, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("BMKGEN_CODE", os.path.abspath(os.path.join(HERE, "..", "..", "..", "..")))
sys.path[:0] = [ROOT, os.path.join(HERE, "..", ".."), HERE]
from scipy.spatial import cKDTree
import mw_plan as M
from bmk_robot_galaxea_r1pro import serve_path as SP, r1pro as R1, r1pro_reach as RR
O, U, V, TOP = np.array([.492, 5.579]), np.array([.899, -.438]), np.array([.438, .899]), .898
SCENE = M.ASSETS + "/simready/scenes/real2sim/scene_798a54acd50446d094ec0aa1002ef19d/bmk_serve/genie_g2/background.usda"
MU = float(os.environ.get("MW_U", 3.43))
MW_TURN = float(os.environ.get("MW_TURN", 0.))      # deg, the microwave turned on the counter (0 = parallel to its edge; > 0 counter-clockwise from above)
def cworld(u, v): return O + u * U + v * V
def mw_pose(mv, g): return [*cworld(MU, mv), TOP + g['base_z'] + .001], math.degrees(math.atan2(U[1], U[0])) + MW_TURN
def spot_front(uv, mv, g): return (np.linalg.inv(SP.front_frame(*mw_pose(mv, g))) @ np.array([*cworld(*uv), 0, 1.]))[:2].tolist()
_C = os.path.expanduser("~/scratch_lobby_mw/lobby_cloud.npz")
def lobby_cloud():
    if not os.path.exists(_C):
        from pxr import Usd, UsdGeom
        s = Usd.Stage.Open(SCENE); t = M.tris(s, s.GetPrimAtPath("/World/Aligned/Collision")) if 0 else None
        m = s.GetPrimAtPath("/World/Aligned/Collision/Mesh/Mesh"); X = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(m)); q = np.array(m.GetAttribute("points").Get(), float); q = (np.c_[q, np.ones(len(q))] @ X)[:, :3]
        t = q[np.array(m.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)]; c = t.mean(1); t = t[(abs(c[:, 0] - 1) < 5) & (abs(c[:, 1] - 3) < 5) & (c[:, 2] < 2.2)]
        np.savez_compressed(_C, P=M.thin(M.sample(t, 20000), .008).astype(np.float32))
    return np.load(_C)["P"].astype(float)


class LWorld(M.World):
    def __init__(self, mv, g):
        M.MW, M.DOOR, M.HALF = M.ASSETS + '/' + g['usd'], g['door'], g['base_z']; self.g = g
        super().__init__(); self.mv = mv; xyz, yaw = mw_pose(mv, g); self.Tf = SP.front_frame(xyz, yaw); Ti = np.linalg.inv(self.Tf)
        P = lobby_cloud(); Q = P[:, :2] @ Ti[:2, :2].T + Ti[:2, 3]; k = (abs(Q[:, 0]) < 1.6) & (abs(Q[:, 1]) < 1.6) & (P[:, 2] > .05); env = np.c_[Q, P[:, 2]][k]
        from pxr import Usd
        st = Usd.Stage.Open(M.MW); body = M.own2world(M.sample(M.tris(st, st.GetPseudoRoot(), (M.DOOR,)), 60000))
        g = np.mgrid[.005:.79:.01, MU - .31:min(MU + .45, 3.88):.01].reshape(2, -1).T; g = (O + np.outer(g[:, 1], U) + np.outer(g[:, 0], V)) @ Ti[:2, :2].T + Ti[:2, 3]
        self.env = np.r_[env, body, np.c_[g, np.full(len(g), TOP)]]; self.cab = cKDTree(M.thin(self.env, .006)); self.vdir = self.Tf[:2, :2].T @ V; self.v0 = float((self.Tf[:2, 3] - O) @ V)      # counter depth of a front-frame point: v0 + xy . vdir
    TOUCH = {"grip_handle": 1, "pull": 1, "let_go": 1, "back_off": 1, "to_handle": 1, "push": 1, "inside": 1, "clear_door": 1, "shut": 1, "press": 1, "off_door": 1}
    def clear(self, ch, q, Tb, w, cup=None):
        worst = (9.0, ""); Rd = M.rz(math.radians(w["door"])); fr, _ = ch.fk_frames(q[None]); hinge = np.array(self.g["hinge"])
        for n, l, P in self.parts:
            i, Tl = ch.link_frame_index(l); T = Tb @ fr[0, i] @ Tl
            if n == "f1": P = P + [0, w["jaw"], 0]
            if n == "f2": P = P - [0, w["jaw"], 0]
            x = P @ T[:3, :3].T + T[:3, 3]; d = min(self.cab.query(x, distance_upper_bound=.3)[0].min(), .3); under = x[(self.v0 + x[:, :2] @ self.vdir > 0) & (x[:, 2] < TOP)]
            if len(under): d = min(d, (under[:, 2] - TOP).min())
            if not (n in ("f1", "f2", "hand") and w["run"] in self.TOUCH):
                y = x.copy(); y[:, :2] -= hinge; y = y @ Rd.T; y[:, :2] += hinge; d = min(d, self.door.query(y, distance_upper_bound=.3)[0].min())
            if cup is not None: 
                c = np.maximum(np.hypot(x[:, 0] - cup[0], x[:, 1] - cup[1]) - .033, 0); h = np.maximum(np.maximum(TOP - x[:, 2], x[:, 2] - TOP - .08), 0); d = min(d, np.hypot(c, h).min())
            if d < worst[0]: worst = (float(d), n)
        return worst


def shut_table(wd, r, yf, cam, ths=np.arange(100, -.1, -5)):
    """tool points whose hand (level, yaw = -yf x door angle) just touches the door's outer face at radius r"""
    g, out = wd.g, []; off = np.array([-.0295, 0, -.22565]); H = np.r_[[p for n, l, p in wd.parts if n in ("hand", "f1", "f2")][0], [p for n, l, p in wd.parts if n == "f1"][0], [p for n, l, p in wd.parts if n == "f2"][0]] - off
    D = wd.door.data.copy(); D[:, :2] -= g["hinge"]
    for th in ths:
        a = math.radians(th); n = np.array([-math.cos(a), math.sin(a)]); c = np.array(g["hinge"]) + SP.rot2(-a) @ np.array([-g["door_in"], -r]); yw = -yf * th
        Rt = SP.tool_T(SP.W(p=[0, 0, 0], yaw=yw), np.eye(4), 0, cam)[:3, :3]; X = H @ np.column_stack([Rt[:, 0], Rt[:, 1], Rt[:, 2]]).T if 0 else H @ (Rt @ np.diag([1, 1, 1]) @ _L7T).T
        # hand points in the door frame (door closed): move along the outward normal until nothing is inside the door
        lo = 0.0
        for s_ in np.arange(.20, -.02, -.002):
            q = X[:, :2] + c + n * s_ - g["hinge"]; q = q @ SP.rot2(a).T; z = X[:, 2] + g["handle_z"] + TOP
            near = cKDTree(D).query(np.c_[q, z], distance_upper_bound=.05)[0].min()
            if near < .003: lo = s_; break
        p = c + n * lo; out.append([float(th), round(float(p[0]), 4), round(float(p[1]), 4), round(yw, 2)])
    return out
# link7 axes -> tool axes (x = y x z, y = closing = +y, z = approach = -z)
_L7T = np.array([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])


HEAD = [float(v) for v in os.environ["HEAD_VIEW"].split(",")] if os.environ.get("HEAD_VIEW") else None      # max azimuth, max elevation (deg) of the microwave front in the head camera
from scipy.spatial.transform import Rotation as _Ro
ZED = np.eye(4); ZED[:3, :3] = _Ro.from_euler("xyz", (-1.9199, 0, -1.5708)).as_matrix(); ZED[:3, 3] = (.065511, .060003, .47598)      # zed_joint of the URDF
def head_view(ch, Q, Ti, full=False):
    """(azimuth, elevation) deg of the middle of the microwave front in the head camera (zed_link: optical frame, no neck)"""
    fr, _ = ch.fk_frames(Q); i, Tf = ch.link_frame_index("torso_link4"); C = fr[:, i] @ Tf @ ZED; p = np.array([t @ [0, 0, TOP + .13, 1.0] for t in Ti])[:, :3] - C[:, :3, 3]; v = np.einsum("nji,nj->ni", C[:, :3, :3], p)
    az, el = np.degrees(np.arctan2(v[:, 0], v[:, 2])), np.degrees(np.arctan2(v[:, 1], v[:, 2])); n = list(ch.names); pt = np.degrees(Q[:, [n.index(f"torso_joint{k}") for k in (1, 2, 3)]].sum(1))      # pt: torso pitch, < 0 = bent forward
    return (az, el, pt) if full else (az, el + 1000. * ((pt < -HEAD[2]) | (pt > HEAD[3])) if HEAD and len(HEAD) > 2 else el)


def search(wd, ws, stances, seeds=None, cams=(1, -1), n_check=40, verbose=1, stop=.03, max_jump=.22, cup_spot=None):
    R1.set_ee("gripper"); sv = RR.Solver(M.URDF); ch = sv.ch; D = SP.dense(ws); t0 = time.time(); I4 = np.eye(4)
    seeds = sv.seeds if seeds is None else np.r_[seeds, sv.seeds]
    rows = [(si, c, k) for si in range(len(stances)) for c in cams for k in range(len(seeds))]; Ti = [np.linalg.inv(M._T(s)) for s in stances]
    targ = lambda i: np.array([Ti[si] @ SP.tool_T(D[i], I4, TOP, c) for si, c, k in rows])
    T = targ(0); Q, pe, re, _ = ch.solve_batch(T[:, :3, 3], T[:, :3, :3], seeds[[r[2] for r in rows]], sv.active, sv.lo, sv.hi, "pose", [], sv.q_rest, sv.P)
    ok = (pe < .003) & (re < .03); rows = [r for r, o in zip(rows, ok) if o]; Q = Q[ok]
    if HEAD and len(Q): az, el = head_view(ch, Q, [Ti[r[0]] for r in rows]); k_ = (np.abs(az) < HEAD[0]) & (np.abs(el) < HEAD[1]); print("[search] starts with the microwave in the head camera", int(k_.sum()), "of", len(k_), flush=True); rows = [r for r, o in zip(rows, k_) if o]; Q = Q[k_]
    if not len(Q): return None
    _, u = np.unique(np.c_[[r[0] for r in rows], [r[1] for r in rows], np.round(Q, 1)], axis=0, return_index=True); rows = [rows[i] for i in u]; Q = Q[u]; n0 = len(Q); H, jump, err = [Q], np.zeros(len(Q)), np.zeros(len(Q))
    for i in range(1, len(D)):
        T = targ(i); Qn, pe, re, _ = ch.solve_batch(T[:, :3, 3], T[:, :3, :3], Q, sv.active, sv.lo, sv.hi, "pose", [], sv.q_rest, sv.P)
        jump = np.maximum(jump, np.abs(Qn - Q).max(1)); err = np.maximum(err, pe + .1 * re); H.append(Qn); Q = Qn; g = (jump < max_jump) & (err < .006)
        if HEAD: az, el = head_view(ch, Q, [Ti[r[0]] for r in rows]); g &= (np.abs(az) < HEAD[0]) & (np.abs(el) < HEAD[1])
        if not g.any(): print(f"[search] {n0} starts, none past {D[i]['name']} ({i}/{len(D)}) {time.time()-t0:.0f}s", flush=True); return None
        rows = [r for r, o in zip(rows, g) if o]; Q = Q[g]; jump = jump[g]; err = err[g]; H = [h[g] for h in H]
    print(f"[search] {n0} starts -> {len(rows)} whole paths ({len(D)} points) {time.time()-t0:.0f}s stances {sorted({tuple(np.round(stances[r[0]],2).tolist()) for r in rows})[:12]}", flush=True)
    best = None; placed = next((i for i, w in enumerate(D) if w["name"] == "up"), 0 if D[0]["part"] == "close" else 10**9)
    seen = {}; order = []
    for r in np.argsort(jump):
        if seen.get(rows[r][:2], 0) < 2: seen[rows[r][:2]] = seen.get(rows[r][:2], 0) + 1; order.append(r)
    for r in order[:n_check]:
        si, c, _ = rows[r]; w = (9, "", "")
        for i in range(0, len(D), 3):
            x = wd.clear(ch, H[i][r], M._T(stances[si]), D[i], cup_spot if i >= placed else None)
            if x[0] < w[0]: w = (*x, D[i]["name"])
            if best and w[0] <= best["clear"][0]: break
        if best is None or w[0] > best["clear"][0]:
            best = {"clear": w, "stance": list(map(float, stances[si])), "cam": c, "jump": float(jump[r]), "q0": {n: round(float(x), 5) for n, x in zip(ch.names, H[0][r])}, "q1": {n: round(float(x), 5) for n, x in zip(ch.names, H[-1][r])}, "Q": [h[r].tolist() for h in H]}
            print("[search]  best", w, best["stance"], "cam", c, "jump", round(best["jump"], 3), f"{time.time()-t0:.0f}s", flush=True)
        if best["clear"][0] >= stop: break
    return best


def base_ok(wd, sts, need):
    """front-frame stances whose base (x -.40 .. .25, half width .34) stays `need` away from the scan below 1.6 m"""
    P = lobby_cloud(); k = cKDTree(P[P[:, 2] < 1.6][:, :2]); g = np.array(np.meshgrid(np.linspace(-.40, .25, 14), np.linspace(-.34, .34, 15))).reshape(2, -1).T; o = []
    for s in sts:
        q = g @ SP.rot2(math.radians(s[2])).T + s[:2]; q = q @ wd.Tf[:2, :2].T + wd.Tf[:2, 3]
        if k.query(q)[0].min() > need: o.append(s)
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", nargs="?", default="split"); ap.add_argument("--model", default="black"); ap.add_argument("--mw-v", type=float, default=.42); ap.add_argument("--out", default=""); ap.add_argument("--alpha", type=float, default=SP.ALPHA)
    ap.add_argument("--cup", type=float, nargs=2, default=[-.02, .035]); ap.add_argument("--spot", type=float, nargs=2, default=[3.77, .16], help="u v"); ap.add_argument("--close", type=float, nargs=2, help="r yaw-factor"); a = ap.parse_args()
    g = SP.MODELS[a.model]; wd = LWorld(a.mw_v, g); spot = spot_front(a.spot, a.mw_v, g); xm = min(-.72, -a.mw_v - .30); R = {}
    ST = [(x, y, w) for x in (xm, xm - .08, xm - .16) for y in (.12, .20, .28) for w in (0, 10, 20)]
    ST = base_ok(wd, [(x, y, w) for x in np.round(np.arange(-.68, -.97, -.04), 2) for y in ((-.12, -.04, .04, .12, .20, .28) if HEAD else (.04, .12, .20, .28)) for w in ((-40, -30, -20, -10, 0, 10, 20) if HEAD else (-10, 0, 10, 20))], .06); print("open stances with a free base", len(ST))
    if a.what in ("split", "open"): R["open_cup"] = search(wd, SP.open_part(a.alpha, g) + SP.cup_part(a.cup, spot, g), ST, cup_spot=spot, n_check=30, stop=.025)
    if a.what in ("split", "close"):
        STc = [(x, y, w) for x in (xm, xm - .12, xm - .24) for y in (-.1, .1, .3, .5) for w in (0, 20, -20)]
        STc = base_ok(wd, [(x, y, w) for x in np.arange(-.72, -1.05, -.04 if HEAD else -.08) for y in (np.arange(-.2, .61, .1)) for w in (0, 20, -20, *((10, -10, -30) if HEAD else ()))], .08); print("close stances with a free base", len(STc))
        for r, yf in ([a.close] if a.close else [(r, y) for r in (.18, .24, .30) for y in (0.0, .35, .7)]):
            for cam in (1, -1):
                sh = shut_table(wd, r, yf, cam); b = search(wd, SP.close_part(sh, g), STc, cams=(cam,), cup_spot=spot, n_check=12, stop=.02)
                print("CLOSE r", r, "yaw", yf, "cam", cam, b and (b["clear"], b["stance"], round(b["jump"], 3)), flush=True)
                if b and (not R.get("close") or b["clear"][0] > R["close"]["clear"][0]): R["close"] = dict(b, shut=sh, r=r, yf=yf)
    for k, b in R.items(): print("RESULT", a.model, k, b and (b["clear"], b["stance"], b["cam"], round(b["jump"], 3), b.get("r"), b.get("yf")))
    if a.out: json.dump({"model": a.model, "mw_v": a.mw_v, "spot": spot, "cup": a.cup, "alpha": a.alpha, **R}, open(a.out, "w"))
