"""Lobby scene without its black microwave (baked into the Gaussian splats and the scan mesh): hide its splats, continue
the tiled wall and the counter top behind it with copies of clean splats, stand the notice card on the new microwave, cut
its collision out and close the counter with a box. Output: <scene>/bmk_mw/{microwave_out.usdc, scene.usda, genie_g2/background.usda}"""
import sys, os, shutil
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Sdf, Gf, Vt
ROOT = sys.argv[1]; OUT = ROOT + "/bmk_mw"; os.makedirs(OUT + "/genie_g2", exist_ok=True)
G, CM = "/World/Aligned/Gaussian/Gaussians/gaussians", "/World/Aligned/Collision/Mesh/Mesh"
O, U, V = np.array([.492, 5.579]), np.array([.899, -.438]), np.array([.438, .899]); TOP = .898
SH0 = .2820948
s = Usd.Stage.Open(ROOT + "/bmk/genie_g2/background.usda"); xc = UsdGeom.XformCache()
g = s.GetPrimAtPath(G); M = np.array(xc.GetLocalToWorldTransform(g)); Mi = np.linalg.inv(M); A = {k: np.array(g.GetAttribute(k).Get()) for k in ("positions", "scales", "opacities", "radiance:sphericalHarmonicsCoefficients")}
Q = g.GetAttribute("orientations").Get(); QA = np.array([[q.GetReal(), *q.GetImaginary()] for q in Q], np.float32)
P = (np.c_[A["positions"].astype(float), np.ones(len(QA))] @ M)[:, :3]; d = P[:, :2] - O; u, v, z = d @ U, d @ V, P[:, 2]
def world(u_, v_, z_): return np.c_[O + np.outer(u_, U) + np.outer(v_, V), z_]
card = (u > 3.36) & (u < 3.66) & (v > .36) & (v < .62) & (z > 1.185) & (z < 1.50)
box = (u > 3.13) & (u < 3.80) & (v > .26) & (v < .785) & (z > .906) & (z < 1.52)
wall_bad = (u > 3.13) & (u < 3.80) & (v >= .785) & (v < 1.30) & (z > .88) & (z < 1.24)       # dark smear behind the old body
top_bad = (u > 3.13) & (u < 3.80) & (v > .26) & (v < .80) & (z > .84) & (z <= .906)
kill = (box | wall_bad | top_bad) & ~card
# tile period along the wall: autocorrelation of the light grout lines
wl = (abs(v - .80) < .012) & (z > .95) & (z < 1.3) & (u > 1.2) & (u < 2.2); lum = (.5 + SH0 * A["radiance:sphericalHarmonicsCoefficients"]).mean(1)
h, e = np.histogram(u[wl], np.arange(1.2, 2.2, .002), weights=lum[wl]); n_, _ = np.histogram(u[wl], np.arange(1.2, 2.2, .002)); h = h / np.maximum(n_, 1); h -= h.mean()
ac = np.correlate(h, h, "full")[len(h) - 1:]; lag = 25 + int(np.argmax(ac[25:60])); per = lag * .002
fine = [(np.sum(np.exp(2j * np.pi * u[wl] / p) * lum[wl]).__abs__(), p) for p in np.arange(per - .004, per + .004, .0001)]; per = max(fine)[1]
def phase(a, b):
    k = (abs(v - .80) < .012) & (z > .95) & (z < 1.3) & (u > a) & (u < b); return np.angle(np.sum(np.exp(2j * np.pi * u[k] / per) * np.maximum(lum[k] - .35, 0)))
src0, src1 = 1.27, 1.66; w = 0.67; new = []
shift = (phase(3.72, 3.88) - phase(src0, src1)) / (2 * np.pi) * per
base = round((3.13 - src0) / per) * per + shift
print("tile period", round(per, 4), "phase shift", round(shift, 4), "killed", kill.sum(), "card", card.sum())
span = int((src1 - src0) / per) * per
for k in range(int(np.ceil(w / span))):
    for nm, sel in (("wall", (v >= .785) & (v < .86) & (z > .88) & (z < 1.24)), ("top", (v > .26) & (v < .80) & (z > .84) & (z <= .906))):
        du = base + k * span; m = sel & (u >= src0) & (u < src0 + span) & (u + du >= 3.13) & (u + du < 3.80) & (A["opacities"] > .05); i = np.flatnonzero(m); new.append((i, world(u[i] + du, v[i], z[i]))); print(nm, k, round(du, 3), len(i))
C0 = (u[card].mean(), v[card].mean(), z[card].min()); print("card at", np.round(C0, 3))
pos, sc, op, sh, qq = A["positions"].copy(), A["scales"].copy(), A["opacities"].copy(), A["radiance:sphericalHarmonicsCoefficients"].copy(), QA.copy()
ND = float(os.environ.get("CARD_DU", -.065)), float(os.environ.get("CARD_DV", 0.0)); wp = world(u[card] + ND[0], v[card] + ND[1], z[card] - C0[2] + TOP + .252); pos[card] = (np.c_[wp, np.ones(len(wp))] @ Mi)[:, :3]
free = np.flatnonzero(kill); op[free] = 0; sc[free] = 1e-6; n = 0
I = np.concatenate([a for a, b in new]); W = np.concatenate([b for a, b in new]); assert len(I) <= len(free), (len(I), len(free))
t = free[:len(I)]; pos[t] = (np.c_[W, np.ones(len(W))] @ Mi)[:, :3]; sc[t], op[t], sh[t], qq[t] = A["scales"][I], A["opacities"][I], sh[I], QA[I]
L = Sdf.Layer.CreateNew(OUT + "/microwave_out.usdc") if not os.path.exists(OUT + "/microwave_out.usdc") else Sdf.Layer.FindOrOpen(OUT + "/microwave_out.usdc"); L.Clear(); o = Usd.Stage.Open(L)
p = o.OverridePrim(G); T = Sdf.ValueTypeNames
for nm, ty, val in (("positions", T.Point3fArray, Vt.Vec3fArray.FromNumpy(pos.astype(np.float32))), ("scales", T.Float3Array, Vt.Vec3fArray.FromNumpy(sc.astype(np.float32))), ("opacities", T.FloatArray, Vt.FloatArray.FromNumpy(op.astype(np.float32))), ("radiance:sphericalHarmonicsCoefficients", T.Float3Array, Vt.Vec3fArray.FromNumpy(sh.astype(np.float32)))):
    p.CreateAttribute(nm, ty, False).Set(val)
p.CreateAttribute("orientations", T.QuatfArray, False).Set(Vt.QuatfArray.FromNumpy(np.c_[qq[:, 1:], qq[:, :1]].astype(np.float32)))
chk = p.GetAttribute("orientations").Get(); same = np.flatnonzero(~kill)[0]; assert abs(chk[int(same)].GetReal() - Q[int(same)].GetReal()) < 1e-6
m = s.GetPrimAtPath(CM); M2 = np.array(xc.GetLocalToWorldTransform(m)); q = np.array(m.GetAttribute("points").Get(), float); q = (np.c_[q, np.ones(len(q))] @ M2)[:, :3]
f = np.array(m.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3); assert (np.array(m.GetAttribute("faceVertexCounts").Get()) == 3).all()
c = q[f].mean(1); dd = c[:, :2] - O; cu, cv = dd @ U, dd @ V; cut = (cu > 3.12) & (cu < 3.88) & (cv > .24) & (cv < .775) & (c[:, 2] > .86) & (c[:, 2] < 1.52); TABLES = {"coffee": (1.279, 2.129, .40, .3784), "round": (-2.473, 5.540, .455, .7444)}    # scanned table tops -> plain discs (a cup of many hulls on the dense scan mesh takes minutes per second)
for x_, y_, r_, z_ in TABLES.values(): cut |= (np.hypot(c[:, 0] - x_, c[:, 1] - y_) < r_ + .01) & (abs(c[:, 2] - z_) < .035)
print("collision faces cut", cut.sum())
mo = o.OverridePrim(CM); mo.CreateAttribute("faceVertexIndices", T.IntArray, False).Set(Vt.IntArray.FromNumpy(f[~cut].reshape(-1).astype(np.int32))); mo.CreateAttribute("faceVertexCounts", T.IntArray, False).Set(Vt.IntArray.FromNumpy(np.full((~cut).sum(), 3, np.int32)))
def slab(name, u0, u1, v0, v1, z0, z1):
    b = UsdGeom.Cube.Define(o, "/World/BmkMicrowaveOut/" + name); b.CreateSizeAttr(1.0); b.CreatePurposeAttr("guide"); cc = world(np.array([(u0 + u1) / 2]), np.array([(v0 + v1) / 2]), np.array([(z0 + z1) / 2]))[0]
    R = np.eye(4); R[0, :3], R[1, :3] = [U[0] * (u1 - u0), U[1] * (u1 - u0), 0], [V[0] * (v1 - v0), V[1] * (v1 - v0), 0]; R[2, 2] = z1 - z0; R[3, :3] = cc
    b.AddTransformOp().Set(Gf.Matrix4d(R)); UsdPhysics.CollisionAPI.Apply(b.GetPrim())
UsdGeom.Xform.Define(o, "/World/BmkMicrowaveOut"); slab("counter", 3.12, 3.885, .005, .79, TOP - .04, TOP); slab("wall", 3.12, 3.885, .80, .84, TOP, 1.5)
for n, (x_, y_, r_, z_) in TABLES.items():
    b = UsdGeom.Cylinder.Define(o, "/World/BmkMicrowaveOut/table_" + n); b.CreateRadiusAttr(r_); b.CreateHeightAttr(.03); b.CreatePurposeAttr("guide"); UsdGeom.Xformable(b).AddTranslateOp().Set(Gf.Vec3d(x_, y_, z_ - .015)); UsdPhysics.CollisionAPI.Apply(b.GetPrim())
o.GetRootLayer().Save()
open(OUT + "/scene.usda", "w").write('#usda 1.0\n(\n    defaultPrim = "World"\n    doc = "lobby without its black microwave (lobby_scene.py)"\n    kilogramsPerUnit = 1\n    metersPerUnit = 1\n    subLayers = [\n        @./microwave_out.usdc@,\n        @../bmk/scene.usda@\n    ]\n    upAxis = "Z"\n)\n')
t = open(ROOT + "/bmk/genie_g2/background.usda").read(); assert t.count("@../scene.usda@") == 1; open(OUT + "/genie_g2/background.usda", "w").write(t)
os.system(f"ls -la {OUT}")
