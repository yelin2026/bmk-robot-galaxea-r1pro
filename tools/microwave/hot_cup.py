"""Full paper cup for the lobby task: the scanned cup with 200 g instead of 6 g and plain convex hulls instead of 256-voxel SDFs.
Writes <assets>/simready/objects/internal/lobby/hot_cup/asset.usda. usage: hot_cup.py <assets>"""
import os, sys
from pxr import Usd, UsdGeom, UsdPhysics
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
s.GetRootLayer().Save(); print("hulls instead of sdf:", n, f)
