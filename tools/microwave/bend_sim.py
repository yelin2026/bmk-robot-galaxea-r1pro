"""Bend-down test in the lobby: the R1 Pro holds a full cup (200 g), drives 40 cm up to the table stance, bends, sets the
cup down, lets go and straightens up. pass = cup upright on the table (tilt <= 5 deg, within 2 cm of the spot) 2 s after the
hand has left, max tilt on the way <= 15 deg, no robot link touching the table.
usage: bend_sim.py --cands tab_coffee.json --i 0 --out DIR --gpu N [--err dx dy dyaw]"""
import argparse, faulthandler, json, math, os, sys, time
faulthandler.dump_traceback_later(150, repeat=True); T0 = time.time(); TM = {'sim': 0., 'contact': 0., 'log': 0.}
ap = argparse.ArgumentParser(); ap.add_argument("--cands", required=True); ap.add_argument("--i", type=int, default=0); ap.add_argument("--out", required=True); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--err", type=float, nargs=3, default=[0, 0, 0]); ap.add_argument("--cup-kg", type=float, default=.2); ap.add_argument("--eval-code", default=""); ap.add_argument("--video", type=int, default=1)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "active_gpu": a.gpu, "physics_gpu": a.gpu, "multi_gpu": False, "extra_args": ["--/plugins/carb.tasking.plugin/threadCount=32"]})
import numpy as np, omni.usd
from pxr import Usd, UsdGeom, UsdPhysics, UsdLux, Gf, PhysxSchema
from scipy.spatial.transform import Rotation as R
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", ".."), HERE]
from bmk_robot_galaxea_r1pro import r1pro_gripper as H
ASSETS = os.environ.get("ASSETS", "/geniesim_assets"); HZ = 120; TOP, HALF, PLATE_Z = .898, .126, .898 + .126 - .091

import mw_plan as MP
from bmk_robot_galaxea_r1pro import r1pro as R1, r1pro_reach as RR
J = json.load(open(a.cands)); C = J["cands"][a.i]; ST, TG, ZT = np.array(C["stance"]), np.array(C["target"]), J["top"]; GZ = .050
R1.set_ee("gripper"); sv = RR.Solver(ASSETS + "/robot/galaxea_r1pro/r1pro/urdf/r1pro_original_mirror.urdf"); ch = sv.ch
def tool_R(yaw):
    c, s = math.cos(yaw), math.sin(yaw); ap_, cl = (np.array([0, 0, -1.]), np.array([c, s, 0.]) * C["cam"]) if C["mode"] == "down" else (np.array([c, s, 0.]), np.array([-s, c, 0.]) * C["cam"])
    return np.column_stack([np.cross(cl, ap_), cl, ap_])
ctx = omni.usd.get_context(); ctx.open_stage(ASSETS + "/simready/scenes/real2sim/real2sim_3661b2fc1810463097fc1cd329c9887f/bmk_mw/genie_g2/background.usda")
for _ in range(30): app.update()
st = ctx.get_stage()
for p in st.Traverse():
    if p.IsA(UsdPhysics.Scene): PhysxSchema.PhysxSceneAPI.Apply(p).CreateTimeStepsPerSecondAttr(HZ)
g = UsdGeom.Cube.Define(st, "/World/TestFloor"); g.CreateSizeAttr(1.0); g.CreatePurposeAttr("guide"); x = UsdGeom.Xformable(g); x.AddTranslateOp().Set(Gf.Vec3d(0, 0, -.05)); x.AddScaleOp().Set(Gf.Vec3f(30, 30, .1)); UsdPhysics.CollisionAPI.Apply(g.GetPrim())
def ref(path, usd, pos, yaw):
    p = st.DefinePrim(path, "Xform"); p.GetReferences().AddReference(usd); x = UsdGeom.Xformable(p); x.ClearXformOpOrder()
    for n in [q.GetName() for q in p.GetProperties() if q.GetName().startswith("xformOp:")]: p.RemoveProperty(n)
    x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*pos)); q = R.from_euler("z", yaw, degrees=True).as_quat(); x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(q[3]), *map(float, q[:3]))); return p
f_ = np.array([math.cos(math.radians(ST[2])), math.sin(math.radians(ST[2]))]); base0 = ST.copy(); base0[:2] -= .40 * f_; base1 = ST + a.err
# the robot is spawned with its root at the start stance; the virtual base joints are relative to it
rp = st.DefinePrim("/World/Robot", "Xform"); rp.GetReferences().AddReference(ASSETS + "/robot/galaxea_r1pro/r1pro_gripper.usda"); rx = UsdGeom.Xformable(rp); rx.ClearXformOpOrder()
rx.AddTransformOp(opSuffix="pose").Set(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), float(base0[2]))) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(float(base0[0]), float(base0[1]), R1.BASE_HEIGHT_M)))
def rel(b):
    d = R.from_euler("z", -base0[2], degrees=True).apply([b[0] - base0[0], b[1] - base0[1], 0]); return [d[0], d[1], math.radians(b[2] - base0[2])]
q_up = np.array([C["q_up"][n] for n in ch.names]); Tup = MP._T(base0) @ ch.fk(C["q_up"]) if hasattr(ch, "fk") else None
TOOLW = Tup[:3, 3]; cup_z = TOOLW[2] - GZ
cp = ref("/World/Cup", ASSETS + "/simready/objects/internal/lobby/hot_cup/asset.usda", (TOOLW[0], TOOLW[1], cup_z), 0)
for _ in range(5): app.update()
bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(cp).ComputeAlignedRange(); c0, lo = (np.array(bb.GetMin()) + np.array(bb.GetMax())) / 2, np.array(bb.GetMin()); t_ = cp.GetAttribute("xformOp:translate")
t_.Set(Gf.Vec3d(*(np.array(t_.Get()) + [TOOLW[0] - c0[0], TOOLW[1] - c0[1], cup_z - lo[2]])))
for p in Usd.PrimRange(cp):
    if p.HasAPI(UsdPhysics.RigidBodyAPI):
        mm = UsdPhysics.MassAPI.Apply(p); k = a.cup_kg / mm.GetMassAttr().Get(); mm.GetMassAttr().Set(a.cup_kg); I = mm.GetDiagonalInertiaAttr().Get()
        if I is not None and I[0] > 0: mm.GetDiagonalInertiaAttr().Set(I * k)
tr = UsdGeom.Cube.Define(st, "/World/Tray"); tr.CreateSizeAttr(1.0); x = UsdGeom.Xformable(tr); x.AddTranslateOp().Set(Gf.Vec3d(float(TOOLW[0]), float(TOOLW[1]), float(cup_z - .006))); x.AddScaleOp().Set(Gf.Vec3f(.05, .05, .01)); UsdPhysics.CollisionAPI.Apply(tr.GetPrim())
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
L7 = XFormPrim("/World/Robot/right_arm_link7"); CUP = XFormPrim("/World/Cup/Links/cup")
def pose(v):
    p, q = v.get_world_poses(); q = np.asarray(q[0], float); return np.array(p[0], float), R.from_quat([q[1], q[2], q[3], q[0]])
TCP = np.array(H.TYPES["power"]["tcp_xyz"]); frames = []
if a.video:
    from isaacsim.sensors.camera import Camera
    from isaacsim.core.utils.viewports import set_camera_view
    cams = []
    for n, e, g in (("side", tuple(np.r_[ST[:2] + .3 * f_ + 1.9 * np.array([f_[1], -f_[0]]), 1.5]), tuple(np.r_[ST[:2] + .35 * f_, .75])), ("near", tuple(np.r_[TG - .1 * f_ + 1.0 * np.array([f_[1], -f_[0]]), .95]), tuple(np.r_[TG, .45]))):
        c = Camera("/World/Cam_" + n, resolution=(640, 480)); c.initialize(); UsdGeom.Camera(st.GetPrimAtPath("/World/Cam_" + n)).GetHorizontalApertureAttr().Set(24.0); set_camera_view(np.array(e), np.array(g), "/World/Cam_" + n); cams.append(c)

def full(q, jaw, b):
    v = np.zeros(len(names))
    for k, x in {"left_arm_joint1": 0., "left_arm_joint2": 1.5, "left_arm_joint4": -1.5}.items(): v[idx[k]] = x
    for n, x in zip(ch.names, q): v[idx[n]] = x
    for j in H.FINGER_JOINTS: v[idx[j]] = jaw
    v[idx["base_footprint_x_joint"]], v[idx["base_footprint_y_joint"]], v[idx["base_footprint_rz_joint"]] = rel(b); return v
log, n_step, phase, hits = [], 0, "settle", {}
from omni.physx import get_physx_scene_query_interface, get_physx_simulation_interface
from pxr import PhysicsSchemaTools
for p in Usd.PrimRange(st.GetPrimAtPath("/World/Robot")):
    if p.HasAPI(UsdPhysics.RigidBodyAPI): PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
def contacts():
    h, d = get_physx_simulation_interface().get_contact_report()
    for c in h:
        u, w = str(PhysicsSchemaTools.intToSdfPath(c.actor0)), str(PhysicsSchemaTools.intToSdfPath(c.actor1)); r, o = (u, w) if "/Robot/" in u else (w, u)
        if "/Robot/" in o or "/Cup" in o or "Tray" in o or "TestFloor" in o or "wheel" in r or "base_link" in r or "MainFloor" in o: continue
        k = r.split("/")[-1] + " | " + "/".join(o.split("/")[-2:]); D_ = d[c.contact_data_offset:c.contact_data_offset + c.num_contact_data]
        if not len(D_): continue
        f = sum(math.dist((0, 0, 0), tuple(x.impulse)) for x in D_) * HZ; m = min(D_, key=lambda x: x.separation); h_ = hits.setdefault(k, {"gap_cm": 9., "force_N": 0., "phase": phase, "at": []})
        if m.separation * 100 < h_["gap_cm"]: h_.update(gap_cm=round(m.separation * 100, 2), phase=phase, at=[round(float(v), 3) for v in m.position])
        h_["force_N"] = round(max(h_["force_N"], f), 2)
def step(v):
    global n_step
    art.apply_action(ArticulationAction(joint_positions=v)); r = bool(a.video) and n_step % 12 == 0
    t_ = time.time(); world.step(render=r); n_step += 1; t2_ = time.time(); contacts(); t3_ = time.time(); TM['sim'] += t2_ - t_; TM['contact'] += t3_ - t2_
    if n_step % 60 == 0: print('[T]', phase, 'sim s', round(n_step / HZ, 2), 'wall', round(time.time() - T0), {k: round(x, 1) for k, x in TM.items()}, flush=True)
    if n_step % 6 == 0:
        c, rc = pose(CUP); l, rl = pose(L7); jp = art.get_joint_positions(); log.append({"t": round(n_step / HZ, 3), "phase": phase, "cup": [round(float(x), 4) for x in c], "tilt": round(math.degrees(math.acos(np.clip(rc.apply([0, 0, 1])[2], -1, 1))), 2), "tool": [round(float(x), 4) for x in l + rl.apply(TCP)], "fingers": [round(float(jp[idx[j]]), 4) for j in H.FINGER_JOINTS]})
    if r:
        im = [c.get_rgba() for c in cams]
        if all(i is not None and np.asarray(i).size for i in im): frames.append(np.hstack([np.asarray(i)[:, :, :3].astype("uint8") for i in im]))
def say(): print("[BEND]", phase, json.dumps(log[-1]), flush=True)
def lin(v0, v1, s):
    n = max(1, int(s * HZ))
    for k in range(n): u = .5 - .5 * math.cos(math.pi * (k + 1) / n); v = v0 + (v1 - v0) * u; step(v)
    return v
v = full(q_up, .0475, base0); art.set_joint_positions(v); art.set_joint_velocities(np.zeros(len(v)))
for _ in range(HZ // 2): step(v)
say(); phase = "grip"; v = lin(v, full(q_up, .020, base0), 1.0); v = lin(v, v, .5); say()
st.GetPrimAtPath("/World/Tray").SetActive(False); phase = "held"; v = lin(v, v, 1.0); say()
phase = "drive"; v = lin(v, full(q_up, .020, base1), 2.6); v = lin(v, v, .8); say()
# re-solve from the measured base (the executor does the same): straight down to the table
Ti = np.linalg.inv(MP._T(base1)); Rw = tool_R(math.radians(ST[2] + C["yaw"])); q = q_up.copy(); Qd = []; zt = ZT + GZ + .006; jump = worst = 0
for i in range(45, -1, -1):
    T = np.eye(4); T[:3, :3] = Rw; T[:3, 3] = [TG[0], TG[1], zt + i * .0147]; T = Ti @ T
    n, pe, re, _ = ch.solve_batch(T[None, :3, 3], T[None, :3, :3], q[None], sv.active, sv.lo, sv.hi, "pose", [], sv.q_rest, sv.P); jump = max(jump, float(np.abs(n[0] - q).max())); worst = max(worst, float(pe[0])); q = n[0]; Qd.append(q)
print("[BEND] down path jump", round(jump, 3), "worst m", round(worst, 4), flush=True)
phase = "bend"; v = lin(v, full(Qd[0], .020, base1), 1.0)
def path(Q, jaw, s):
    global v
    N = int(s * HZ)
    for k in range(N):
        u = (.5 - .5 * math.cos(math.pi * (k + 1) / N)) * (len(Q) - 1); j = min(int(u), len(Q) - 2); v = full(Q[j] + (Q[j + 1] - Q[j]) * (u - j), jaw, base1); step(v)
path(Qd, .020, 7.0); v = lin(v, v, .5); say()
phase = "release"; v = lin(v, full(Qd[-1], .0475, base1), .8); v = lin(v, v, .4); say(); phase = "rise"
if C["mode"] == "down": path(Qd[::-1], .0475, 4.0)
else:
    B = []; q = Qd[-1].copy()
    for i in range(1, 17):
        T = np.eye(4); T[:3, :3] = Rw; T[:3, 3] = [*(TG - i * .01 * Rw[:2, 2]), zt]; T = Ti @ T; n, pe, re, _ = ch.solve_batch(T[None, :3, 3], T[None, :3, :3], q[None], sv.active, sv.lo, sv.hi, "pose", [], sv.q_rest, sv.P); q = n[0]; B.append(q)
    path([Qd[-1]] + B, .0475, 2.5)
v = lin(v, v, 2.0); say(); e = log[-1]; held = [x for x in log if x["phase"] in ("held", "drive", "bend")]
off = float(np.hypot(e["cup"][0] - TG[0], e["cup"][1] - TG[1])); tb = [f'{k}: {h}' for k, h in hits.items() if h['force_N'] > .05 or h['gap_cm'] < 0]
rest = [x for x in log if x["phase"] == "bend"][-1]; res = {"ok": bool(e["tilt"] <= 5 and off < .02 and abs(e["cup"][2] - ZT) < .02 and max(x["tilt"] for x in held) <= 15 and not tb), "tilt_end": e["tilt"], "off_cm": round(off * 100, 2), "cup_z_above_table": round(e["cup"][2] - ZT, 4), "tilt_max_held": max(x["tilt"] for x in held), "robot_contacts": tb, "near": {k: h["gap_cm"] for k, h in hits.items()}, "stance": ST.tolist(), "mode": C["mode"], "err": a.err}
json.dump({"result": res, "log": log}, open(a.out + "/res.json", "w")); print("[BEND] RESULT", json.dumps(res), flush=True)
from PIL import Image
os.makedirs(a.out + "/frames", exist_ok=True)
for i, f in enumerate(frames): Image.fromarray(f).save(a.out + f"/frames/{i:04d}.jpg", quality=85)
app.close()
