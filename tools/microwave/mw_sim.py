"""Simulation test of mw_plan.py's plan: R1 Pro + microwave (free standing on the counter) + paper cup on the turntable.
usage (sim host): geniesim-host-env.sh python3 mw_sim.py --plan plan.json --out DIR --gpu N [--err dx dy] [--base-err dx dy dyaw]
--cup-true: real cup position; after the door the cup is looked at again (true position + --err) and the reach re-solved. pass = door >= 90 deg, microwave moved < 1 cm, cup out
of the microwave, held 3 s and through a 25 cm drive back, tilt <= 15 deg."""
import argparse, json, math, os, sys
ap = argparse.ArgumentParser(); ap.add_argument("--plan", required=True); ap.add_argument("--out", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--err", type=float, nargs=2, default=[0, 0]); ap.add_argument("--base-err", type=float, nargs=3, default=[0, 0, 0]); ap.add_argument("--cup-true", type=float, nargs=2, help="where the cup really stands (default: the planned spot)"); ap.add_argument("--cup-kg", type=float, default=0.2, help="cup with a drink; the empty 6 g cup is squeezed out of the jaw"); ap.add_argument("--fix-mw", type=int, default=1, help="bolt the cabinet to the world (the door stays free)"); ap.add_argument("--replan", type=int, default=1); ap.add_argument("--eval-code", default=""); ap.add_argument("--video", type=int, default=1)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "active_gpu": a.gpu, "physics_gpu": a.gpu, "multi_gpu": False, "extra_args": ["--/plugins/carb.tasking.plugin/threadCount=32"]})
import numpy as np, omni.usd
from pxr import Usd, UsdGeom, UsdPhysics, UsdLux, Gf, PhysxSchema
from scipy.spatial.transform import Rotation as R
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", ".."), HERE]
from bmk_robot_galaxea_r1pro import r1pro_gripper as H
ASSETS = os.environ.get("ASSETS", "/geniesim_assets"); HZ = 120; TOP, HALF, PLATE_Z = .898, .126, .898 + .126 - .091
P = json.load(open(a.plan)); Q = np.array(P["Q"]); rows = P["rows"]
ctx = omni.usd.get_context(); ctx.new_stage()
for _ in range(5): app.update()
st = ctx.get_stage(); UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.Xform.Define(st, "/World"); st.SetDefaultPrim(st.GetPrimAtPath("/World"))
sc = UsdPhysics.Scene.Define(st, "/physicsScene"); sc.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); sc.CreateGravityMagnitudeAttr(9.81)
PhysxSchema.PhysxSceneAPI.Apply(sc.GetPrim()).CreateTimeStepsPerSecondAttr(HZ)
UsdLux.DomeLight.Define(st, "/World/Dome").CreateIntensityAttr(900.0)
dl = UsdLux.DistantLight.Define(st, "/World/Sun"); dl.CreateIntensityAttr(1500.0); UsdGeom.Xformable(dl).AddRotateXYZOp().Set(Gf.Vec3f(35, -25, 0))
def box(path, c, s, col):
    g = UsdGeom.Cube.Define(st, path); g.CreateSizeAttr(1.0); g.CreateDisplayColorAttr([Gf.Vec3f(*col)]); x = UsdGeom.Xformable(g)
    x.AddTranslateOp().Set(Gf.Vec3d(*c)); x.AddScaleOp().Set(Gf.Vec3f(*s)); UsdPhysics.CollisionAPI.Apply(g.GetPrim())
box("/World/Ground", (0, 0, -.05), (12, 12, .1), (.7, .68, .65)); box("/World/Counter", (-.281 + .35, 0, TOP / 2), (.7, 2.2, TOP), (.62, .5, .32))
def ref(path, usd, pos, yaw):
    p = st.DefinePrim(path, "Xform"); p.GetReferences().AddReference(usd); x = UsdGeom.Xformable(p); x.ClearXformOpOrder()
    for n in [q.GetName() for q in p.GetProperties() if q.GetName().startswith("xformOp:")]: p.RemoveProperty(n)
    x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*pos)); q = R.from_euler("z", yaw, degrees=True).as_quat(); x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(q[3]), *map(float, q[:3]))); return p
SPAWN = -2.5                                    # spawned clear of the counter; the virtual base joints bring it to the stance
rp = st.DefinePrim("/World/Robot", "Xform"); rp.GetReferences().AddReference(ASSETS + "/robot/galaxea_r1pro/r1pro_gripper.usda")
rx = UsdGeom.Xformable(rp); (rx.GetTranslateOp() or rx.AddTranslateOp()).Set(Gf.Vec3d(SPAWN, 0, 0))
ref("/World/MW", ASSETS + "/simready/objects/usdcraft/8_office_hallway/microwave/asset.usda", (0, 0, TOP + HALF + .001), -90)
cup_xy = np.array(a.cup_true or P["cup"])
cp = ref("/World/Cup", ASSETS + "/simready/objects/real2sim/real2sim_31d1e7d1350f4d53a5c8ca807b34ada2/asset.usda", (*cup_xy, PLATE_Z + .003), 0)
for _ in range(5): app.update()
bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(cp).ComputeAlignedRange()
c0, lo = (np.array(bb.GetMin()) + np.array(bb.GetMax())) / 2, np.array(bb.GetMin()); t = cp.GetAttribute("xformOp:translate")
t.Set(Gf.Vec3d(*(np.array(t.Get()) + [cup_xy[0] - c0[0], cup_xy[1] - c0[1], PLATE_Z + .002 - lo[2]])))
if a.cup_kg:
    for p in Usd.PrimRange(cp):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            mm = UsdPhysics.MassAPI.Apply(p); k = a.cup_kg / mm.GetMassAttr().Get(); mm.GetMassAttr().Set(a.cup_kg); I = mm.GetDiagonalInertiaAttr().Get()
            if I is not None and I[0] > 0: mm.GetDiagonalInertiaAttr().Set(I * k)
print("[MW] cup bbox", np.array(bb.GetMin()).round(4), np.array(bb.GetMax()).round(4), "masses", [(str(p.GetPath())[-30:], UsdPhysics.MassAPI(p).GetMassAttr().Get()) for p in Usd.PrimRange(cp) if p.HasAPI(UsdPhysics.RigidBodyAPI)], flush=True)
if a.fix_mw:
    cab = "/World/MW/Placement/Model/Links/cabinet"; M = UsdGeom.XformCache().GetLocalToWorldTransform(st.GetPrimAtPath(cab)).RemoveScaleShear()
    fj = UsdPhysics.FixedJoint.Define(st, "/World/MW_fix"); fj.CreateBody1Rel().SetTargets([cab])
    fj.CreateLocalPos0Attr(Gf.Vec3f(M.ExtractTranslation())); fj.CreateLocalRot0Attr(Gf.Quatf(M.ExtractRotationQuat())); fj.CreateLocalPos1Attr(Gf.Vec3f(0)); fj.CreateLocalRot1Attr(Gf.Quatf(1))
from isaacsim.core.api import World
if a.eval_code:
    sys.path.insert(0, a.eval_code)
    from bmk import sim_settings
    SS = dict(sim_settings.canonical("fixed"), physics_dt=1 / HZ, rendering_dt=1 / 60); sim_settings.apply_carb_settings(SS)
world = World(physics_dt=1 / HZ, rendering_dt=1 / 60, stage_units_in_meters=1.0)
if a.eval_code: print("[MW] canonical", sim_settings.apply_physics_settings(st, SS), flush=True)
world.reset()
from isaacsim.core.prims import SingleArticulation, XFormPrim
from isaacsim.core.utils.types import ArticulationAction
art = SingleArticulation(prim_path="/World/Robot/root_fix"); art.initialize(); names = list(art.dof_names); idx = {n: i for i, n in enumerate(names)}
L7 = XFormPrim("/World/Robot/right_arm_link7"); CAB = XFormPrim("/World/MW/Placement/Model/Links/cabinet"); DR = XFormPrim("/World/MW/Placement/Model/Links/door"); CUP = XFormPrim("/World/Cup/Links/cup")
def pose(v):
    p, q = v.get_world_poses(); q = np.asarray(q[0], float); return np.array(p[0], float), R.from_quat([q[1], q[2], q[3], q[0]])
TCP = np.array(H.TYPES["power"]["tcp_xyz"]); frames = []
if a.video:
    from isaacsim.sensors.camera import Camera
    from isaacsim.core.utils.viewports import set_camera_view
    cams = []
    for n, e, g in (("side", (-.95, -1.25, 1.75), (-.25, 0, 1.0)), ("in", (-1.35, .25, 1.55), (0, .03, 1.0))):
        c = Camera("/World/Cam_" + n, resolution=(640, 480)); c.initialize(); UsdGeom.Camera(st.GetPrimAtPath("/World/Cam_" + n)).GetHorizontalApertureAttr().Set(24.0); set_camera_view(np.array(e), np.array(g), "/World/Cam_" + n); cams.append(c)
base = np.array(P["stance"]) + a.base_err
def full(q, jaw, b):
    v = np.zeros(len(names))
    for k, x in {"left_arm_joint1": 0., "left_arm_joint2": 1.5, "left_arm_joint4": -1.5}.items(): v[idx[k]] = x
    for n, x in zip(P["names"], q): v[idx[n]] = x
    for j in H.FINGER_JOINTS: v[idx[j]] = jaw
    v[idx["base_footprint_x_joint"]], v[idx["base_footprint_y_joint"]], v[idx["base_footprint_rz_joint"]] = b[0] - SPAWN, b[1], math.radians(b[2]); return v
log, n_step, phase = [], 0, "settle"
def door_deg(): (_, rc), (_, rd) = pose(CAB), pose(DR); return float(abs((rc.inv() * rd).as_euler("zyx", degrees=True)[0]))
def rec():
    c, rc = pose(CUP); m, rm = pose(CAB); l, rl = pose(L7); jp = art.get_joint_positions()
    log.append({"t": round(n_step / HZ, 3), "phase": phase, "door": round(door_deg(), 2), "mw": [round(float(x), 4) for x in m], "cup": [round(float(x), 4) for x in c], "cup_tilt": round(math.degrees(math.acos(np.clip(rc.apply([0, 0, 1])[2], -1, 1))), 2),
                "tool": [round(float(x), 4) for x in l + rl.apply(TCP)], "fingers": [round(float(jp[idx[j]]), 4) for j in H.FINGER_JOINTS]})
def step(v):
    global n_step
    art.apply_action(ArticulationAction(joint_positions=v)); r = bool(a.video) and n_step % 12 == 0
    world.step(render=r); n_step += 1
    if n_step % 6 == 0: rec()
    if r:
        im = [c.get_rgba() for c in cams]
        if all(i is not None and np.asarray(i).size for i in im): frames.append(np.hstack([np.asarray(i)[:, :, :3].astype("uint8") for i in im]))
v = full(Q[0], rows[0]["jaw"], base); art.set_joint_positions(v); art.set_joint_velocities(np.zeros(len(v)))
for _ in range(HZ): step(v)
m0, cup0 = pose(CAB)[0], pose(CUP)[0]; print("[MW] settled: cup", cup0.round(4), "tilt", log[-1]["cup_tilt"], "mw", m0.round(4), "door", log[-1]["door"], flush=True)
ev = {}
i = 0
while i + 1 < len(rows):
    i += 1
    if a.replan and rows[i]["phase"] == "to_cup":
        a.replan = 0; import mw_plan as MP
        see = pose(CUP)[0][:2] + a.err; q2, r2, j2, e2, w2 = MP.replan_cup(P, Q[i - 1], rows[i - 1], see, base)
        print("[MW] cup seen at", see.round(4).tolist(), "re-solved: joint step", round(j2, 3), "err", round(e2, 4), flush=True)
        Q = np.r_[Q[:i], q2[1:]]; rows = rows[:i] + r2[1:]
    if rows[i]["phase"] != phase:
        if phase != "settle":
            if phase in ("to_handle", "reach_in", "pull", "push", "grip_cup"):
                for _ in range(HZ // 2): step(v)
            ev[phase] = dict(log[-1]); print("[MW]", phase, json.dumps(log[-1]), "plan tool", rows[i - 1]["tool"], flush=True)
        phase = rows[i]["phase"]
    v0, v1 = full(Q[i - 1], rows[i - 1]["jaw"], base), full(Q[i], rows[i]["jaw"], base); n = max(1, round(rows[i]["dt"] * HZ))
    for k in range(n): v = v0 + (v1 - v0) * (k + 1) / n; step(v)
ev[phase] = dict(log[-1]); phase = "hold"
for _ in range(3 * HZ): step(v)
ev["hold"] = dict(log[-1]); phase = "drive"; b = base.copy(); n = int(1.7 * HZ); d = np.array([-.25, 0, 0])
for k in range(n): v = full(Q[-1], rows[-1]["jaw"], b + d * (.5 - .5 * math.cos(math.pi * (k + 1) / n))); step(v)
for _ in range(HZ): step(v)
ev["drive"] = dict(log[-1])
e = log[-1]; mv = float(np.linalg.norm(np.array(e["mw"]) - m0)); door_in = ev["reach_in"]["door"]; tmax = max(x["cup_tilt"] for x in log if x["phase"] in ("grip_cup", "lift", "take_out", "raise", "hold", "drive"))
mvmax = max(float(np.linalg.norm(np.array(x["mw"]) - m0)) for x in log)
before = float(np.linalg.norm(np.array(ev["reach_in"]["cup"]) - ev["push"]["cup"])); near = float(np.linalg.norm(np.array(e["cup"]) - e["tool"]))
res = {"ok": bool(door_in >= 90 and mvmax < .01 and near < .06 and e["cup"][2] > cup0[2] + .05 and tmax <= 15), "door_ok": bool(door_in >= 90 and mvmax < .01), "door_at_reach": door_in, "door_after_pull": ev["pull"]["door"], "mw_moved_max_mm": round(mvmax * 1000, 1), "cup_pushed_before_grip_mm": round(before * 1000, 1),
       "cup_rise": round(e["cup"][2] - cup0[2], 3), "cup_tool_dist": round(near, 3), "tilt_max": tmax, "err": a.err, "base_err": a.base_err, "cup_xy": cup_xy.tolist(), "clear": P["clear"]}
json.dump({"result": res, "events": ev, "log": log}, open(a.out + "/res.json", "w")); print("[MW] RESULT", json.dumps(res), flush=True)
if frames:
    from PIL import Image
    os.makedirs(a.out + "/frames", exist_ok=True)
    for i, f in enumerate(frames): Image.fromarray(f).save(a.out + f"/frames/{i:04d}.jpg", quality=85)
app.close()
