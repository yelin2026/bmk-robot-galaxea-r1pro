"""Second white round table of the lobby (next to the plant, tissue holder on it) as a place to put a cup down: its scanned
top becomes a plain disc, on top of the bmk_mw scene that lobby_scene.py wrote (that one stays as it is: accepted layouts use it).
usage: lobby_table2.py <scene root> -> <scene root>/bmk_mw_t2/{table2.usdc, scene.usda, genie_g2/background.usda}"""
import os, sys
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Sdf, Gf, Vt
ROOT = sys.argv[1]; OUT = ROOT + "/bmk_mw_t2"; os.makedirs(OUT + "/genie_g2", exist_ok=True); CM = "/World/Aligned/Collision/Mesh/Mesh"
X, Y, R, Z = -3.584, 3.504, .455, .7473
s = Usd.Stage.Open(ROOT + "/bmk_mw/genie_g2/background.usda"); m = s.GetPrimAtPath(CM); M = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(m))
q = np.array(m.GetAttribute("points").Get(), float); q = (np.c_[q, np.ones(len(q))] @ M)[:, :3]; f = np.array(m.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3); t = q[f]
c = t.mean(1); cut = (np.hypot(c[:, 0] - X, c[:, 1] - Y) < R + .01) & (abs(c[:, 2] - Z) < .035)
hold = (np.hypot(c[:, 0] - X, c[:, 1] - Y) < R) & (c[:, 2] > Z + .035) & (c[:, 2] < Z + .25); print("faces cut", cut.sum(), "tissue holder faces kept", hold.sum(), c[hold].min(0).round(3), c[hold].max(0).round(3))
F = OUT + "/table2.usdc"; L = Sdf.Layer.FindOrOpen(F) if os.path.exists(F) else Sdf.Layer.CreateNew(F); L.Clear(); o = Usd.Stage.Open(L); T = Sdf.ValueTypeNames
mo = o.OverridePrim(CM); mo.CreateAttribute("faceVertexIndices", T.IntArray, False).Set(Vt.IntArray.FromNumpy(f[~cut].reshape(-1).astype(np.int32))); mo.CreateAttribute("faceVertexCounts", T.IntArray, False).Set(Vt.IntArray.FromNumpy(np.full((~cut).sum(), 3, np.int32)))
UsdGeom.Xform.Define(o, "/World/BmkTable2"); b = UsdGeom.Cylinder.Define(o, "/World/BmkTable2/table_round2"); b.CreateRadiusAttr(R); b.CreateHeightAttr(.03); b.CreatePurposeAttr("guide")
UsdGeom.Xformable(b).AddTranslateOp().Set(Gf.Vec3d(X, Y, Z - .015)); UsdPhysics.CollisionAPI.Apply(b.GetPrim()); o.GetRootLayer().Save()
open(OUT + "/scene.usda", "w").write('#usda 1.0\n(\n    defaultPrim = "World"\n    doc = "bmk_mw + the second round table top as a disc (lobby_table2.py)"\n    kilogramsPerUnit = 1\n    metersPerUnit = 1\n    subLayers = [\n        @./table2.usdc@,\n        @../bmk_mw/scene.usda@\n    ]\n    upAxis = "Z"\n)\n')
open(OUT + "/genie_g2/background.usda", "w").write(open(ROOT + "/bmk_mw/genie_g2/background.usda").read())
