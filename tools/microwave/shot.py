"""render the lobby with the white microwave + cup from a few cameras. shot.py SCENE.usda OUTDIR GPU [--old]"""
import sys, os, math
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "active_gpu": int(sys.argv[3]), "physics_gpu": int(sys.argv[3]), "multi_gpu": False, "width": 1280, "height": 800})
import numpy as np, omni.usd, omni.replicator.core as rep
from pxr import Usd, UsdGeom, Gf
from PIL import Image
O, U, V = np.array([.492, 5.579]), np.array([.899, -.438]), np.array([.438, .899]); W = lambda u, v, z: [*(O + u * U + v * V), z]
ctx = omni.usd.get_context(); ctx.open_stage(sys.argv[1])
for _ in range(30): app.update()
st = ctx.get_stage(); A = "/geniesim_assets/simready/objects/"; out = sys.argv[2]; os.makedirs(out, exist_ok=True)
def ref(path, usd, p, yaw):
    q = st.DefinePrim(path, "Xform"); q.GetReferences().AddReference(usd); x = UsdGeom.Xformable(q); x.ClearXformOpOrder()
    x.AddTransformOp(opSuffix="place").Set(Gf.Matrix4d(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw), Gf.Vec3d(*p)))
MU, MV = 3.43, float(os.environ.get("MW_V", .42))                     # microwave centre in counter coordinates
if "--old" not in sys.argv:
    yaw = math.degrees(math.atan2(U[1], U[0]))                       # own +x (control side) along U, front -y towards the hall
    ref("/World/NewMW", A + "usdcraft/8_office_hallway/microwave/asset.usda", W(MU, MV, .898 + .127), yaw)
    ref("/World/NewCup", A + "real2sim/real2sim_31d1e7d1350f4d53a5c8ca807b34ada2/asset.usda", W(3.76, .16, .90), 0)
cams = {"front": (W(3.4, -1.6, 1.55), W(3.4, .5, 1.1)), "near": (W(2.7, -.7, 1.5), W(3.5, .5, 1.05)), "right": (W(3.85, -.7, 1.45), W(3.2, .6, 1.05)), "hall": ([-.2, 1.0, 1.7], W(3.2, .3, .9)), "table": (W(3.2, -.3, 1.7), [1.26, 2.11, .4])}
for n, (e, t) in cams.items():
    c = rep.create.camera(position=e, look_at=t, focal_length=20); rp = rep.create.render_product(c, (960, 600)); an = rep.AnnotatorRegistry.get_annotator("rgb"); an.attach(rp)
    for _ in range(40): app.update()
    rep.orchestrator.step(rt_subframes=8); Image.fromarray(np.asarray(an.get_data())[:, :, :3]).save(f"{out}/{n}.jpg", quality=88); print("shot", n, flush=True); an.detach(); rp.destroy()
app.close()
