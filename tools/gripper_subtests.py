"""Parallel-gripper grasp sub-test on the R1 Pro (r1pro_gripper.usda): one rigid object on a table-height box, grasped
at a GIVEN point (e.g. the top of a bag handle), not at the centre r1pro_gripper.grasp_rule picks from the whole bbox.
Sequence per seed: above the grasp point -> straight down -> close -> lift -> hold -> drive the base (back, turn, side)
-> hold -> lower the object on the table again and open.
1. probe: PhysX rays through the object along the closing axis = the thickness the simulated collision shape really has
   at each height (the visual mesh says nothing about a convex decomposition)
2. seeds: object pose noise (+- m, +- deg) while the hand goes to the nominal grasp
Pass per seed: lifted >= --lift - 2 cm at the end of hold and drive, object did not slide in the jaw (<= 2 cm relative to
the hand), no blow-up, stands upright (<= 15 deg) after the release.
usage (sim host): geniesim-host-env.sh python3 gripper_subtests.py --usd r1pro_gripper.usda --obj Aligned.usda
  --obj-prim /World/entity --grasp 0 0 0.1075 --out DIR [--gpu 0] [--seeds 5] [--table-z 0.752] [--obj-xy 0.70 -0.20]
--grasp = grasp point in the object's own frame (m); --close-axis x|y = the object axis the jaw closes along."""
import argparse, json, math, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--usd", required=True); ap.add_argument("--obj", required=True); ap.add_argument("--obj-prim", default="")
ap.add_argument("--grasp", type=float, nargs=3, required=True); ap.add_argument("--close-axis", default="y", choices=["x", "y"])
ap.add_argument("--out", required=True); ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--noise", type=float, nargs=2, default=[0.01, 10.0]); ap.add_argument("--table-z", type=float, default=0.752)
ap.add_argument("--obj-xy", type=float, nargs=2, default=[0.70, -0.20]); ap.add_argument("--lift", type=float, default=0.15)
ap.add_argument("--hold", type=float, default=5.0); ap.add_argument("--v", type=float, default=0.2); ap.add_argument("--w", type=float, default=25.0)
ap.add_argument("--images", type=int, default=1); ap.add_argument("--probe-only", action="store_true")
ap.add_argument("--canonical", action="store_true", help="physics settings of the episode runner (evaluate_sim_bmk bmk/sim_settings.py: CPU, TGS, CCD); use it for results comparable with episodes (robot and objects on GPU PhysX sink 1-4 cm into contacts)")
ap.add_argument("--eval-code", default=""); ap.add_argument("--mu", type=float, help="override the object's friction")
ap.add_argument("--iters", type=int, nargs=2, help="override the object's solver position / velocity iterations")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "active_gpu": a.gpu, "physics_gpu": a.gpu, "multi_gpu": False,
                     "extra_args": ["--/plugins/carb.tasking.plugin/threadCount=32"]})
import numpy as np
import omni.usd
from omni.physx import get_physx_scene_query_interface
from pxr import Usd, UsdGeom, UsdPhysics, UsdLux, Gf, PhysxSchema
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bmk_robot_galaxea_r1pro import r1pro_gripper as H
HZ = 120
TORSO0 = {"torso_joint1": 0.7, "torso_joint2": -1.4, "torso_joint3": -0.9, "torso_joint4": 0.0}
REST = {"right_arm_joint1": -1.0, "right_arm_joint2": -0.8, "right_arm_joint4": -1.2,
        "left_arm_joint1": 0.0, "left_arm_joint2": 1.5, "left_arm_joint4": -1.5}
IK_J = ["torso_joint1", "torso_joint2", "torso_joint3"] + [f"right_arm_joint{i}" for i in range(1, 8)]
IK_LIM = {"torso_joint1": (-0.6, 1.7), "torso_joint2": (-2.6, 0.5), "torso_joint3": (-1.2, 1.2)}
BASE = {"x": "base_footprint_x_joint", "y": "base_footprint_y_joint", "yaw": "base_footprint_rz_joint"}
TCP = np.array(H.TYPES["power"]["tcp_xyz"])

ctx = omni.usd.get_context(); ctx.new_stage()
for _ in range(5): app.update()
st = ctx.get_stage(); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.Xform.Define(st, "/World"); st.SetDefaultPrim(st.GetPrimAtPath("/World"))
sc = UsdPhysics.Scene.Define(st, "/physicsScene"); sc.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); sc.CreateGravityMagnitudeAttr(9.81)
PhysxSchema.PhysxSceneAPI.Apply(sc.GetPrim()).CreateTimeStepsPerSecondAttr(HZ)
UsdLux.DomeLight.Define(st, "/World/Dome").CreateIntensityAttr(900.0)
dl = UsdLux.DistantLight.Define(st, "/World/Sun"); dl.CreateIntensityAttr(1500.0); UsdGeom.Xformable(dl).AddRotateXYZOp().Set(Gf.Vec3f(35, 25, 0))
def box(path, center, size, col):
    c = UsdGeom.Cube.Define(st, path); c.CreateSizeAttr(1.0); c.CreateDisplayColorAttr([Gf.Vec3f(*col)])
    x = UsdGeom.Xformable(c); x.AddTranslateOp().Set(Gf.Vec3d(*center)); x.AddScaleOp().Set(Gf.Vec3f(*size)); UsdPhysics.CollisionAPI.Apply(c.GetPrim())
box("/World/Ground", (0, 0, -0.05), (20, 20, 0.1), (.75, .75, .75))
box("/World/Table", (0.83, -0.15, a.table_z - 0.02), (0.6, 0.8, 0.04), (.62, .45, .3))
rob = st.DefinePrim("/World/Robot", "Xform"); rob.GetReferences().AddReference(a.usd)
op = st.DefinePrim("/World/Obj", "Xform")
op.GetReferences().AddReference(a.obj, a.obj_prim) if a.obj_prim else op.GetReferences().AddReference(a.obj)
x = UsdGeom.Xformable(op); x.ClearXformOpOrder()
for name in ("xformOp:translate", "xformOp:orient"):
    if op.HasAttribute(name): op.RemoveProperty(name)
x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(5, 5, 0.5)); x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1, 0, 0, 0))
for _ in range(5): app.update()
bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(op).ComputeAlignedRange()
lo, hi = np.array(bb.GetMin()) - [5, 5, .5], np.array(bb.GetMax()) - [5, 5, .5]
print("[GS] object bbox (own frame)", lo.round(4).tolist(), hi.round(4).tolist(), flush=True)

for p in Usd.PrimRange(op):
    if a.mu is not None and p.HasAPI(UsdPhysics.MaterialAPI):
        m_ = UsdPhysics.MaterialAPI(p); m_.CreateStaticFrictionAttr().Set(a.mu); m_.CreateDynamicFrictionAttr().Set(a.mu)
    if a.iters and p.HasAPI(UsdPhysics.RigidBodyAPI):
        r_ = PhysxSchema.PhysxRigidBodyAPI.Apply(p); r_.CreateSolverPositionIterationCountAttr().Set(a.iters[0]); r_.CreateSolverVelocityIterationCountAttr().Set(a.iters[1])
from isaacsim.core.api import World
if a.canonical:
    sys.path.insert(0, a.eval_code)
    from bmk import sim_settings
    SS = dict(sim_settings.canonical("fixed"), physics_dt=1 / HZ, rendering_dt=1 / 60); sim_settings.apply_carb_settings(SS)
world = World(physics_dt=1 / HZ, rendering_dt=1 / 60, stage_units_in_meters=1.0)
if a.canonical: print("[GS] canonical", sim_settings.apply_physics_settings(st, SS), flush=True)
world.reset()
from isaacsim.core.prims import SingleArticulation, XFormPrim, SingleRigidPrim
from isaacsim.core.utils.types import ArticulationAction
art = SingleArticulation(prim_path="/World/Robot/root_fix"); art.initialize()
names = list(art.dof_names); idx = {n: i for i, n in enumerate(names)}
view = art._articulation_view; bodies = list(view.body_names); l7i = bodies.index("right_arm_link7")
lim = np.array(view.get_dof_limits())[0]; L7 = XFormPrim("/World/Robot/right_arm_link7"); IKI = [idx[j] for j in IK_J]
RB = SingleRigidPrim("/World/Obj"); RB.initialize()
shots = []
if a.images:
    from isaacsim.sensors.camera import Camera
    from isaacsim.core.utils.viewports import set_camera_view
    cam = Camera("/World/Cam", resolution=(960, 720)); cam.initialize()
    UsdGeom.Camera(st.GetPrimAtPath("/World/Cam")).GetHorizontalApertureAttr().Set(24.0)
def shot(name, eye, tgt):
    if not a.images: return
    from PIL import Image
    set_camera_view(np.array(eye), np.array(tgt), "/World/Cam")
    for _ in range(14): world.render()                     # annotators lag a few frames behind the physics state
    im = cam.get_rgba()
    if im is not None and im.size: Image.fromarray(np.asarray(im)[:, :, :3].astype("uint8")).save(os.path.join(a.out, name + ".png")); shots.append(name)

def q_home():
    q = np.zeros(len(names))
    for k, v in {**TORSO0, **REST, **H.OPEN}.items(): q[idx[k]] = v
    return q
def jaw(q, f):
    q = q.copy()
    for j in H.FINGER_JOINTS: q[idx[j]] = H.OPEN_Q + (H.CLOSED_Q - H.OPEN_Q) * f
    return q
def teleport(q): art.set_joint_positions(q); art.set_joint_velocities(np.zeros(len(q))); art.apply_action(ArticulationAction(joint_positions=q))
def step(q, n=1, cb=None):
    for _ in range(n):
        art.apply_action(ArticulationAction(joint_positions=q)); world.step(render=False)
        if cb: cb()
def l7():
    p, qq = L7.get_world_poses(); qq = qq[0]; return np.array(p[0], float), R.from_quat([qq[1], qq[2], qq[3], qq[0]])
def obj():
    p, qq = RB.get_world_pose(); return np.array(p, float), R.from_quat([qq[1], qq[2], qq[3], qq[0]])
def ik(q, p_t, R_t, iters=300):
    q = q.copy()
    for it in range(iters):
        teleport(q); world.step(render=False); p, Rc = l7(); ep = p_t - p; er = (R_t * Rc.inv()).as_rotvec()
        if np.linalg.norm(ep) < 5e-4 and math.degrees(np.linalg.norm(er)) < .3: return q, True
        J = np.array(view.get_jacobians())[0]; J = J[l7i - 1 if J.shape[0] == len(bodies) - 1 else l7i][:, IKI]
        dq = np.clip(J.T @ np.linalg.solve(J @ J.T + .0025 * np.eye(6), np.concatenate([ep, er])), -.2, .2)
        for k, (j, i) in enumerate(zip(IK_J, IKI)):
            l, h = IK_LIM.get(j, (-9, 9)); q[i] = float(np.clip(q[i] + dq[k], max(l, lim[i][0]), min(h, lim[i][1])))
    return q, False
def put(dx=0, dy=0, dyaw=0, away=False):
    p = np.array([5., 5., .5]) if away else np.array([a.obj_xy[0] + dx, a.obj_xy[1] + dy, a.table_z - lo[2] + .002])
    qq = R.from_euler("z", yaw0 + dyaw, degrees=True).as_quat()
    RB.set_world_pose(p, np.array([qq[3], *qq[:3]])); RB.set_linear_velocity(np.zeros(3)); RB.set_angular_velocity(np.zeros(3))
yaw0 = 0.0 if a.close_axis == "y" else 90.0               # the jaw closes along world y
res = {"args": vars(a), "bbox": [lo.tolist(), hi.tolist()], "probe": [], "seeds": []}

# 1. probe: collision thickness along the closing axis (world y) per height, at 5 positions across
teleport(q_home()); put(); step(q_home(), HZ)
p0, R0 = obj(); rest_tilt = math.degrees((R.from_euler("z", yaw0, degrees=True).inv() * R0).magnitude())
print("[GS] rests at", p0.round(4).tolist(), "tilt", round(rest_tilt, 2), flush=True)
Q = get_physx_scene_query_interface()
def ray(o, d, L=.6):
    h = Q.raycast_closest(tuple(map(float, o)), tuple(map(float, d)), L)
    return np.array([h["position"][0], h["position"][1], h["position"][2]]) if h["hit"] and "/Obj" in h["rigidBody"] else None
z_top = p0[2] + hi[2]
for z in np.arange(z_top - .004, z_top - .125, -.01):
    row = {"above_bottom": round(float(z - p0[2] - lo[2]), 4), "thick": []}
    for dx in (-.04, -.02, 0, .02, .04):
        f, b = ray((p0[0] + dx, p0[1] - .3, z), (0, 1, 0)), ray((p0[0] + dx, p0[1] + .3, z), (0, -1, 0))
        row["thick"].append(None if f is None or b is None else round(float(b[1] - f[1]), 4))
    res["probe"].append(row); print("[GS] probe", row, flush=True)
json.dump(res, open(a.out + "/res.json", "w"), indent=1)
shot("table", (0.05, -1.15, 1.35), (0.7, -.2, .9))
if a.probe_only: app.close(); sys.exit(0)

# 2. arm path with the object away (two jaw yaws: 0 and 180 deg about the vertical are the same grasp)
put(away=True)
Gp = np.array([a.obj_xy[0], a.obj_xy[1], a.table_z - lo[2]]) + R.from_euler("z", yaw0, degrees=True).apply(a.grasp)
sol = None
for ry in (0, 180):
    Rh = R.from_euler("z", ry, degrees=True); c = Gp - Rh.apply(TCP)            # link7 z up: approach -z, closing +-y
    q_pre, ok = ik(q_home(), c + [0, 0, .15], Rh); q = q_pre; down, up = [], []
    for k in range(1, 9): q, o = ik(q, c + [0, 0, .15 * (1 - k / 8)], Rh, 80); ok &= o; down.append(q)
    for k in range(1, 9): q, o = ik(q, c + [0, 0, a.lift * k / 8], Rh, 80); ok &= o; up.append(q)
    print("[GS] ik jaw yaw", ry, ok, flush=True)
    if ok: sol = (Rh, q_pre, down, up); res["jaw_yaw"] = ry; break
if sol is None:
    res["error"] = "no IK"; json.dump(res, open(a.out + "/res.json", "w"), indent=1); app.close(); sys.exit(2)
Rh, q_pre, down, up = sol
def follow(seq, sec, f, cb=None):
    n = int(sec * HZ)
    for i in range(n):
        u = (i + 1) / n * (len(seq) - 1); k = min(int(u), len(seq) - 2); step(jaw(seq[k] + (seq[k + 1] - seq[k]) * (u - k), f), 1, cb)
rng = np.random.default_rng(0)
noise = [(0., 0., 0.)] + [tuple(rng.uniform(-1, 1, 3) * [a.noise[0], a.noise[0], a.noise[1]]) for _ in range(a.seeds - 1)]
for s, (dx, dy, dyaw) in enumerate(noise):
    teleport(jaw(q_pre, 0)); put(dx, dy, dyaw); step(jaw(q_pre, 0), HZ); z0 = obj()[0][2]
    follow([q_pre] + down, 2.0, 0)
    if s == 0: shot("over_handle", (0.62, -.95, 1.2), (.7, -.2, .93))
    pt, _ = obj(); moved = float(np.linalg.norm(pt[:2] - [a.obj_xy[0] + dx, a.obj_xy[1] + dy]))
    for i in range(int(1.2 * HZ)): step(jaw(down[-1], (i + 1) / (1.2 * HZ)))
    step(jaw(down[-1], 1), HZ // 2)
    fq = [float(art.get_joint_positions()[idx[j]]) for j in H.FINGER_JOINTS]
    def rel():
        pl, Rl = l7(); po, Ro = obj(); return Rl.inv().apply(po - pl), Rl.inv() * Ro
    r0p, r0R = rel(); m = {"slide": 0., "swing": 0., "v": 0., "zmin": 9.}; stage = {}
    def cb():
        rp, rR = rel(); g0 = r0p + r0R.apply(a.grasp); g1 = rp + rR.apply(a.grasp)
        m["slide"] = max(m["slide"], float(np.linalg.norm(g1 - g0))); m["swing"] = max(m["swing"], math.degrees((rR * r0R.inv()).magnitude()))
        m["v"] = max(m["v"], float(np.linalg.norm(RB.get_linear_velocity())))
    def mark(n): stage[n] = {"dz": round(float(obj()[0][2] - z0), 4), "slide": round(m["slide"], 4), "swing_deg": round(m["swing"], 1)}
    follow([down[-1]] + up, 2.0, 1, cb); mark("lift")
    step(jaw(up[-1], 1), int(a.hold * HZ), cb); mark("hold")
    if s == 0: shot("held", (0.15, -1.2, 1.4), (.7, -.2, 1.0))
    # drive: back 0.6 m, turn 90 deg, side 0.6 m, and the same way back; the virtual base joints are position targets
    q = jaw(up[-1], 1)
    for j, d in (("x", -.6), ("yaw", math.pi / 2), ("y", -.6), ("y", .6), ("yaw", -math.pi / 2), ("x", .6)):
        n = int(abs(d) / (math.radians(a.w) if j == "yaw" else a.v) * HZ); b = q[idx[BASE[j]]]
        for i in range(n): q[idx[BASE[j]]] = b + d * (.5 - .5 * math.cos(math.pi * (i + 1) / n)); step(q, 1, cb)
        step(q, HZ // 2, cb)
        if s == 0 and j == "y" and d < 0: shot("driving", (-1.9, -1.7, 1.6), (-.6, -.2, .9))
    mark("drive"); held = stage["hold"]["dz"] > a.lift - .02 and stage["drive"]["dz"] > a.lift - .02
    follow([up[-1]] + up[::-1][1:] + [down[-1]], 2.5, 1); step(jaw(down[-1], 1), HZ // 2)
    for i in range(int(.8 * HZ)): step(jaw(down[-1], 1 - (i + 1) / (.8 * HZ)))
    follow(down[::-1] + [q_pre], 1.5, 0); step(jaw(q_pre, 0), HZ)
    pe, Re = obj(); tilt = math.degrees(math.acos(np.clip(Re.apply([0, 0, 1])[2], -1, 1)))
    ok = bool(held and m["slide"] < .02 and m["v"] < 2 and tilt < 15 and abs(pe[2] - z0) < .02)
    r = {"seed": s, "noise": [round(float(v), 4) for v in (dx, dy, dyaw)], "ok": ok, "pushed_on_descent": round(moved, 4),
         "jaw_gap": round(fq[0] + fq[1], 4), "stages": stage, "vmax": round(m["v"], 2), "end_tilt": round(tilt, 1), "end_dz": round(float(pe[2] - z0), 4)}
    res["seeds"].append(r); print("[GS] seed", json.dumps(r), flush=True)
    if s == 0: shot("released", (0.05, -1.15, 1.35), (0.7, -.2, .9))
    json.dump(res, open(a.out + "/res.json", "w"), indent=1)
res["pass"] = f"{sum(r['ok'] for r in res['seeds'])}/{len(res['seeds'])}"; res["images"] = shots
json.dump(res, open(a.out + "/res.json", "w"), indent=1); print("[GS] RESULT", res["pass"], flush=True); app.close()
