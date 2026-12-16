"""Task variant of the 12-16 lobby release (scene_798a54ac...: the microwave is already out of the splats and stands in the scene
as an object, notice card gone). The serve_hot_drink layouts bring their own microwave (its pose is part of the layout), so:
  - the scene's own microwave, its preview camera and render settings are switched off,
  - the counter gets the flat top and wall of lobby_scene.py (the release has a hole in the counter collision at u 3.6-3.8, v < .24),
  - the coffee table and both white round tables get plain discs at the scanned height (the release has the round ones 7 mm low).
Same collision shapes and names as bmk_mw / bmk_mw_t2 of the old release: accepted layouts stay valid.
usage: lobby_scene2.py <scene root> -> <scene root>/bmk_serve/{serve.usdc, scene.usda, genie_g2/background.usda}"""
import os, sys
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Sdf, Gf, Vt
ROOT = sys.argv[1]; OUT = ROOT + "/bmk_serve"; os.makedirs(OUT + "/genie_g2", exist_ok=True); CM = "/World/Aligned/Collision/Mesh/Mesh"; T = Sdf.ValueTypeNames
O, U, V = np.array([.492, 5.579]), np.array([.899, -.438]), np.array([.438, .899]); TOP = .898
DISCS = {"BmkMicrowaveOut/table_coffee": (1.279, 2.129, .40, .3784), "BmkMicrowaveOut/table_round": (-2.473, 5.540, .455, .7444), "BmkTable2/table_round2": (-3.584, 3.504, .455, .7473)}
OFF = ("/World/Objects/MicrowaveBlack", "/World/PlanarCollision/LobbyWindowRoundTable", "/World/PlanarCollision/LobbyBarRoundTable", "/World/LobbyCounterCamera", "/World/Render")
s = Usd.Stage.Open(ROOT + "/scene.usda"); m = s.GetPrimAtPath(CM); M = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(m))
q = np.array(m.GetAttribute("points").Get(), float); q = (np.c_[q, np.ones(len(q))] @ M)[:, :3]
f = np.array(m.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3); assert (np.array(m.GetAttribute("faceVertexCounts").Get()) == 3).all()
c = q[f].mean(1); d = c[:, :2] - O; u, v = d @ U, d @ V; cut = (u > 3.12) & (u < 3.88) & (v > .24) & (v < .775) & (c[:, 2] > .86) & (c[:, 2] < 1.52)
for x, y, r, z in DISCS.values(): cut |= (np.hypot(c[:, 0] - x, c[:, 1] - y) < r + .01) & (abs(c[:, 2] - z) < .035)
F = OUT + "/serve.usdc"; L = Sdf.Layer.FindOrOpen(F) if os.path.exists(F) else Sdf.Layer.CreateNew(F); L.Clear(); o = Usd.Stage.Open(L)
for p in OFF: assert s.GetPrimAtPath(p), p; o.OverridePrim(p).SetActive(False)
mo = o.OverridePrim(CM); mo.CreateAttribute("faceVertexIndices", T.IntArray, False).Set(Vt.IntArray.FromNumpy(f[~cut].reshape(-1).astype(np.int32))); mo.CreateAttribute("faceVertexCounts", T.IntArray, False).Set(Vt.IntArray.FromNumpy(np.full((~cut).sum(), 3, np.int32)))
for g in ("BmkMicrowaveOut", "BmkTable2"): UsdGeom.Xform.Define(o, "/World/" + g)
def slab(name, u0, u1, v0, v1, z0, z1):
    b = UsdGeom.Cube.Define(o, "/World/BmkMicrowaveOut/" + name); b.CreateSizeAttr(1.0); b.CreatePurposeAttr("guide"); xy = O + (u0 + u1) / 2 * U + (v0 + v1) / 2 * V
    R = np.eye(4); R[0, :2], R[1, :2] = U * (u1 - u0), V * (v1 - v0); R[2, 2] = z1 - z0; R[3, :3] = [*xy, (z0 + z1) / 2]; b.AddTransformOp().Set(Gf.Matrix4d(R)); UsdPhysics.CollisionAPI.Apply(b.GetPrim())
slab("counter", 3.12, 3.885, .005, .79, TOP - .04, TOP); slab("wall", 3.12, 3.885, .80, .84, TOP, 1.5)
for n, (x, y, r, z) in DISCS.items():
    b = UsdGeom.Cylinder.Define(o, "/World/" + n); b.CreateRadiusAttr(r); b.CreateHeightAttr(.03); b.CreatePurposeAttr("guide"); UsdGeom.Xformable(b).AddTranslateOp().Set(Gf.Vec3d(x, y, z - .015)); UsdPhysics.CollisionAPI.Apply(b.GetPrim())
o.GetRootLayer().Save(); print("collision faces cut", cut.sum(), "of", len(f))
head = lambda doc, subs: '#usda 1.0\n(\n    defaultPrim = "World"\n    doc = "%s"\n    kilogramsPerUnit = 1\n    metersPerUnit = 1\n    subLayers = [\n%s\n    ]\n    upAxis = "Z"\n)\n' % (doc, ",\n".join(f"        @{x}@" for x in subs))
open(OUT + "/scene.usda", "w").write(head("lobby 12-16 for serve_hot_drink: own microwave off, flat counter and tables (lobby_scene2.py)", ["./serve.usdc", "../scene.usda"]))
open(OUT + "/genie_g2/background.usda", "w").write(head("genie_sim entry of bmk_serve", ["../scene.usda"]))
