"""Full paper cup for the lobby task: the scanned cup with 200 g instead of 6 g and plain convex hulls instead of 256-voxel SDFs.
Writes <assets>/simready/objects/internal/lobby/hot_cup/asset.usda. usage: hot_cup.py <assets>"""
import json, os, sys
import math
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Sdf, Gf, Vt
A = os.path.expanduser(sys.argv[1]); D = A + "/simready/objects/internal/lobby/hot_cup"; os.makedirs(D, exist_ok=True); f = D + "/asset.usda"; KG = .200
if os.path.exists(f): os.remove(f)
s = Usd.Stage.CreateNew(f); UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(s, 1.0); UsdPhysics.SetStageKilogramsPerUnit(s, 1.0)
s.GetRootLayer().subLayerPaths.append(os.path.relpath(A + "/simready/objects/real2sim/real2sim_31d1e7d1350f4d53a5c8ca807b34ada2/asset.usda", D)); s.SetDefaultPrim(s.GetPrimAtPath("/Asset")); n = 0
for p in s.Traverse():
    if p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Mesh):
        a = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr()
        if a.Get() == "sdf": a.Set("convexHull"); p.RemoveAppliedSchema("PhysxSDFMeshCollisionAPI"); n += 1
    if p.HasAPI(UsdPhysics.RigidBodyAPI):
        m = UsdPhysics.MassAPI.Apply(p); k = KG / m.GetMassAttr().Get(); I = m.GetDiagonalInertiaAttr().Get(); m.GetMassAttr().Set(KG); I is not None and I[0] > 0 and m.GetDiagonalInertiaAttr().Set(I * k); print("body", p.GetPath(), "mass", m.GetMassAttr().Get(), "inertia", m.GetDiagonalInertiaAttr().Get())
# hot coffee (white milk cannot be seen on the white counter): a still surface at 3/4 of the cup (visual only, moves with the cup; the inner wall runs from r 23.6 mm at the
# bottom to 29.9 mm at 76.7 mm). It would reach the rim at 35 deg, so the card's 30 deg limit fits it.
Z, N = .058, 96; R = .0236 + (.0299 - .0236) * Z / .0767
rings = [(0, 0), (.6 * R, 0), (.93 * R, 0), (.975 * R, .00025), (R + .0001, .0008)]
pts = [Gf.Vec3f(0, 0, Z)] + [Gf.Vec3f(r * math.cos(2 * math.pi * i / N), r * math.sin(2 * math.pi * i / N), Z + h) for r, h in rings[1:] for i in range(N)]; cnt, idx = [], []
for i in range(N): cnt.append(3); idx += [0, 1 + i, 1 + (i + 1) % N]
for k in range(len(rings) - 2):
    for i in range(N): a, b = 1 + k * N, 1 + (k + 1) * N; cnt.append(4); idx += [a + i, b + i, b + (i + 1) % N, a + (i + 1) % N]
g = UsdGeom.Mesh.Define(s, "/Asset/Links/cup/Visuals/milk"); g.CreatePointsAttr(Vt.Vec3fArray(pts)); g.CreateFaceVertexCountsAttr(cnt); g.CreateFaceVertexIndicesAttr(idx); g.CreateSubdivisionSchemeAttr("none"); g.CreateDoubleSidedAttr(True)
m = UsdShade.Material.Define(s, "/Asset/Looks/milk"); p = UsdShade.Shader.Define(s, "/Asset/Looks/milk/PreviewSurface"); p.CreateIdAttr("UsdPreviewSurface")
p.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.13, .055, .02)); p.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.02, .008, .003)); p.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.22); p.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.)
m.CreateSurfaceOutput().ConnectToSource(p.CreateOutput("surface", Sdf.ValueTypeNames.Token)); UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
# evaluate_sim_bmk bmk/adapters/liquid_visual.py puts a real fluid here when pictures are taken (then this surface is hidden);
# filled to 61 mm it starts to run out at 34 deg and stays in at 30 deg, the card's limit
g.GetPrim().SetCustomDataByKey("bmk_liquid", json.dumps({"profile": [[.0023, .0238], [.0776, .0299]], "fill_z": .061, "color": [.13, .055, .02], "emissive": [.02, .008, .003]}))
s.GetRootLayer().Save(); print("hulls instead of sdf:", n, f)
