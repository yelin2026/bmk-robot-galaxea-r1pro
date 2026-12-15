"""Black finish for the hallway microwave (same bodies, hinge, handle and collision): materials, keypad panel instead of the
two knobs, latch strip and label as thin visual-only panels. Writes <assets>/simready/objects/internal/lobby/microwave_black/"""
import os, sys
from PIL import Image, ImageDraw
from pxr import Usd, UsdGeom, UsdShade, UsdPhysics, Sdf, Gf, Vt
A = os.path.expanduser(sys.argv[1]); SRC = "simready/objects/usdcraft/8_office_hallway/microwave/asset.usda"; D = A + "/simready/objects/internal/lobby/microwave_black"; os.makedirs(D + "/textures", exist_ok=True)
# keypad panel 66 x 244 mm at 8 px/mm
W, H = 528, 1952; im = Image.new("RGB", (W, H), (13, 13, 14)); d = ImageDraw.Draw(im); w = (222, 222, 218)
d.rectangle((70, 110, 330, 140), fill=w); d.rectangle((60, 215, 468, 520), outline=w, width=9)
for r in range(8):
    for c in range(3):
        x, y = 52 + c * 146, 610 + r * 150; d.rectangle((x, y, x + 132, y + 112), outline=w, width=8); d.rectangle((x + 34, y + 48, x + 98, y + 64), fill=w)
im.save(D + "/textures/keypad.png")
im = Image.new("RGB", (800, 560), (232, 234, 232)); d = ImageDraw.Draw(im); d.rectangle((0, 0, 800, 110), fill=(88, 160, 200))
for k in range(8): d.rectangle((60, 165 + k * 46, 740 if k % 3 else 640, 177 + k * 46), fill=(120, 128, 134))
im.save(D + "/textures/label.png")
f = D + "/asset.usda"
if os.path.exists(f): os.remove(f)
s = Usd.Stage.CreateNew(f); UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(s, 1.0); UsdPhysics.SetStageKilogramsPerUnit(s, 1.0)
s.GetRootLayer().subLayerPaths.append(os.path.relpath(A + "/" + SRC, D)); root = s.GetPrimAtPath("/Microwave"); s.SetDefaultPrim(root); M = "/Microwave/Placement/Model"
def mat(n, c, me, ro):
    sh = UsdShade.Shader(s.OverridePrim(f"{M}/Looks/{n}/PreviewSurface"))
    for k, v, t in (("diffuseColor", Gf.Vec3f(*c), "Color3f"), ("metallic", me, "Float"), ("roughness", ro, "Float")): sh.CreateInput(k, getattr(Sdf.ValueTypeNames, t)).Set(v)
    if max(c) < .05:                       # black parts: weak reflections, else the side facing the lit wall looks grey
        sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1); sh.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.012))
mat("warm_gray_enamel", (.013, .013, .013), 0., .60); mat("ivory_front", (.020, .020, .021), 0., .30); mat("charcoal", (.014, .014, .014), 0., .60); mat("light_cavity_enamel", (.62, .60, .53), 0., .40); mat("smoked_screened_window", (.006, .007, .008), 0., .12); mat("satin_light_gray", (.42, .43, .44), .7, .30)
for n in ("Links/power_knob", "Links/timer_knob", "Joints/power_adjust", "Joints/timer_adjust"): s.OverridePrim(f"{M}/{n}").SetActive(False)
def tex(n, png, ro):
    m = UsdShade.Material.Define(s, f"{M}/Looks/{n}"); p = UsdShade.Shader.Define(s, f"{M}/Looks/{n}/PreviewSurface"); p.CreateIdAttr("UsdPreviewSurface"); p.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(ro)
    r = UsdShade.Shader.Define(s, f"{M}/Looks/{n}/St"); r.CreateIdAttr("UsdPrimvarReader_float2"); r.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    t = UsdShade.Shader.Define(s, f"{M}/Looks/{n}/Tex"); t.CreateIdAttr("UsdUVTexture"); t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./textures/" + png); t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(r.CreateOutput("result", Sdf.ValueTypeNames.Float2), ); p.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(t.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)); m.CreateSurfaceOutput().ConnectToSource(p.CreateOutput("surface", Sdf.ValueTypeNames.Token)); return m
def plain(n, c, ro):
    m = UsdShade.Material.Define(s, f"{M}/Looks/{n}"); p = UsdShade.Shader.Define(s, f"{M}/Looks/{n}/PreviewSurface"); p.CreateIdAttr("UsdPreviewSurface"); p.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*c)); p.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(ro); m.CreateSurfaceOutput().ConnectToSource(p.CreateOutput("surface", Sdf.ValueTypeNames.Token)); return m
cab = s.GetPrimAtPath(M + "/Links/cabinet"); Li = UsdGeom.XformCache().GetLocalToWorldTransform(cab).GetInverse()
def quad(n, pts, m):                                                # asset frame corners, counter-clockwise seen from outside
    g = UsdGeom.Mesh.Define(s, f"{M}/Links/cabinet/Visuals/Skin_{n}"); X = UsdGeom.XformCache().GetLocalToWorldTransform(g.GetPrim().GetParent()).GetInverse()
    g.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(X.Transform(Gf.Vec3d(*p))) for p in pts])); g.CreateFaceVertexCountsAttr([4]); g.CreateFaceVertexIndicesAttr([0, 1, 2, 3]); g.CreateSubdivisionSchemeAttr("none"); g.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(g).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])); UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(m)
bb = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(cab).ComputeAlignedRange(); top = bb.GetMax()[2] + .0006
y = -.1588; quad("keypad", [(.1504, y, -.1188), (.2144, y, -.1188), (.2144, y, .1232), (.1504, y, .1232)], tex("keypad_print", "keypad.png", .28))
wh, bl = plain("latch_strip", (.78, .78, .76), .4), plain("latch_slot", (.01, .01, .01), .6); ys = -.1378
quad("strip", [(.1445, ys, -.112), (.1490, ys, -.112), (.1490, ys, .118), (.1445, ys, .118)], wh)
# outer side panels share the light cavity material: the faces that look outwards (+-x / back) go to the black enamel
import numpy as np
gm = s.GetPrimAtPath(M + "/Links/cabinet/Visuals/Mesh"); G = UsdGeom.Mesh(gm); P = np.array(G.GetPointsAttr().Get()); T = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(gm)); P = (np.c_[P, np.ones(len(P))] @ T)[:, :3]
cn = np.array(G.GetFaceVertexCountsAttr().Get()); ix = np.array(G.GetFaceVertexIndicesAttr().Get()); o = np.r_[0, np.cumsum(cn)]
sub = lambda n: UsdGeom.Subset(s.GetPrimAtPath(str(gm.GetPath()) + "/material_" + n)); L, B = sub("light_cavity_enamel"), sub("warm_gray_enamel"); out = []
for f_ in L.GetIndicesAttr().Get():
    v = P[ix[o[f_]:o[f_ + 1]]]; n_ = np.cross(v[1] - v[0], v[2] - v[0]); n_ /= np.linalg.norm(n_) + 1e-12; c_ = v.mean(0); outward = (abs(c_[0]) > .2 and n_[0] * c_[0] > 0 and abs(n_[0]) > .7)
    print("cavity face", int(f_), c_.round(3), n_.round(2), "-> outer side" if outward else "")
    if outward: out.append(int(f_))
L.GetIndicesAttr().Set(Vt.IntArray([int(i) for i in L.GetIndicesAttr().Get() if int(i) not in out])); B.GetIndicesAttr().Set(Vt.IntArray(sorted([int(i) for i in B.GetIndicesAttr().Get()] + out)))
s.GetRootLayer().Save(); print("saved", f, "cabinet", bb.GetMin(), bb.GetMax())
for p in Usd.PrimRange(cab):
    if p.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(p).ComputePurpose() != "guide": print(p.GetPath(), UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0].GetPath(), [x.GetName() for x in p.GetAllChildren()])
