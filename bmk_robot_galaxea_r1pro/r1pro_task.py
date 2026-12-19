"""s6 for the Galaxea R1 Pro + Wuji hand (robot.preset r1pro): one task USD per layout for evaluate_sim_bmk's R1 Pro
runner (tools/r1pro/run_episode.py), the manifest and the reference-solution plans (docs/R1PRO.md). Same layout as
robots/g1_task.py without the G1 parts (no Dex1 physics layer, no pelvis height, no squat):

  <out>/r1pro_tasks/<name>.usda        root layer: customLayerData {init_joint_positions_deg, layout_json, robot}
      subLayers  <out>/r1pro_tasks/<name>/scene.usda   foreground objects /World/Objects/<Name> (genie_task.write_scene)
                 /geniesim_assets/<background>          scene USD or the per-layout wrapper (genie_task.write_wrapper)
      /World/Task      customData task {task_id, layout, instruction_en / zh, robot_xy, robot_yaw_deg, source}
      /World/Robot     reference to the combined R1 Pro + Wuji USD (robot/galaxea_r1pro/r1pro_wuji.usda), Xform at the
                       layout start (x, y, yaw) on the floor; the base then moves on the virtual joints
                       base_footprint_{x,y,rz}_joint relative to it (the runner sets the drives / root fixed joint)
  <out>/contract.yaml   prims /World/Objects/<Name>, robot_radius_m, control_hz 30
  <out>/manifest_r1pro.json   per layout (docs/R1PRO.md "Manifest")
  artifacts/s6_build/<task_id>/<layout>_plan_r1pro.json   reference-solution plan (docs/R1PRO.md "Plan")
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

from bmkgen import genie_task as GT
from bmkgen.schema import AssetMeta, Layout, RobotCard, SceneMeta, TaskSpec
from . import r1pro as R1

MANIFEST = "manifest_r1pro.json"
TASK_DIR = "r1pro_tasks"
ASSETS_CTR = "/geniesim_assets"
PLAN_TEMPLATES = ("pick_place", "place_on", "place_slot", "shelf_to_cart", "cart_to_surface")
CHAIN_TEMPLATES = ("tidy_chain", "serve_hot_drink")      # several pick-and-place legs with given grasp points: oracle_chain.py
NAV_TEMPLATES = ("nav_point", "nav_goto", "nav_avoid")
POUR_TEMPLATES = ("pour",)              # r1pro_pour.py: right hand, source held around its body, liquid (PBD; the runner simulates it alone on GPU, robot and objects on CPU)
SWEEP_TEMPLATES = ("tool_sweep",)       # r1pro_sweep.py: right hand, held broom, bits pushed into a pinned dustpan
CUP_GRASP_OUT_M, CUP_GRASP_Z_M = 0.002, 0.010   # coffee cup handle (coffee_cup/ckkwmj, cup frame): the pads (x +-12.5 mm)
#                             2 mm further out than the handle's middle: 4 mm of air to the cup's wall; pads z -0.004..0.035
GRASP_MARGIN_M = 0.0        # r1pro_hand limits are object widths already (s3 adds rules.GRASP_MARGIN_M for s1)


def _rel_assets(ctx, host_path: str) -> str:
    root = next((h for h, c in ctx.p.path_map if c == ASSETS_CTR), None)
    hp = str(host_path)
    return hp[len(root) + 1:] if root and hp.startswith(root) else hp


def grasp_type(width_m: float) -> str:
    lim = R1.hand_limits()
    return "pinch" if width_m <= lim.get("pinch", 0.0) - GRASP_MARGIN_M else "power"


def ceiling_z(scene: Optional[SceneMeta], xy, z: float) -> Optional[float]:
    """top z of the lowest scene surface above (x, y, z) (the shelf board over a layer), None if open above"""
    if scene is None:
        return None
    from shapely.geometry import Point, Polygon
    pt = Point(float(xy[0]), float(xy[1]))
    tops = []
    for s in scene.surfaces:
        if s.top_z > z + 0.03 and s.polygon and len(s.polygon) >= 3 and Polygon(s.polygon).buffer(0.02).contains(pt):
            tops.append(float(s.top_z))
    return round(min(tops), 4) if tops else None


def plan(task: TaskSpec, layout: Layout, assets: Dict[str, AssetMeta], scene: Optional[SceneMeta] = None) -> dict:
    """reference-solution plan of one layout for bmk_robot_galaxea_r1pro/oracle_server.py: start, stances (grasp / place or the
    nav goal), the object, its s1 grasps (object frame) that fit the Wuji hand, place target / drop point. Poses are
    re-read from ground truth at run time."""
    sites = layout.params.get("sites") or []
    out = {"task_id": task.task_id, "layout": layout.name, "template": task.template, "arm": "right",
           "end_effector": R1.EE,
           "start": [float(layout.robot_xy[0]), float(layout.robot_xy[1]), float(layout.robot_yaw_deg)]}
    if task.template in NAV_TEMPLATES:
        geo = layout.params.get("geo") or {}
        goal = geo.get("goal_stance") or (sites[0]["stance"] if sites else None)
        if goal is None:
            out["error"] = "navigation layout without a goal stance"
            return out
        out.update(kind="nav", sites=[{"key": "goal", "stance": [float(v) for v in goal]}])
        return out
    if task.template in CHAIN_TEMPLATES:
        ch = layout.params["chain"]
        at = {x.prim: x for x in layout.placements}
        legs = []
        for lg in ch["legs"]:
            p0 = at[lg["obj"]]
            legs.append({"start_xyz": [float(v) for v in p0.xyz], "start_yaw_deg": float(p0.yaw_deg), **lg,
                         "obj": GT.obj_name(lg["obj"]), "obj_prim": lg["obj"], "asset_id": p0.asset_id})
        out.update(kind="chain", legs=legs, q_ready=ch.get("q_ready"), video_cams=ch.get("video_cams"), sites=[])
        if ch.get("serve"):
            out.update(kind="serve", serve=dict(ch["serve"], cup=GT.obj_name(ch["serve"]["cup_prim"])))
            return out
        d = ((layout.checks or {}).get("plan") or {}).get("detail") or {}
        if d.get("signs") is not None:            # solved by the s5 plan check (oracle_chain.solve)
            out.update(signs=d["signs"], q_ready=d["q_ready"])
        return out
    if task.template in SWEEP_TEMPLATES:
        return _plan_sweep(task, layout, assets, out)
    if task.template in POUR_TEMPLATES:
        return _plan_pour(task, layout, assets, out)
    if task.template not in PLAN_TEMPLATES:
        out["error"] = f"template {task.template}: not supported by the R1 Pro reference solution yet"
        return out
    g = next((t for st in sites for t in st.get("targets", []) if t.get("kind") == "grasp"), None)
    pl = next((t for st in sites for t in st.get("targets", []) if t.get("kind") in ("place", "drop")), None)
    if g is None or pl is None or len(sites) < 2:
        out["error"] = "layout without a grasp site and a place site"
        return out
    mode = "drop" if pl.get("kind") == "drop" else "place"
    if mode == "drop":                     # container point (container frame) -> world: object origin released there
        cpl = next(((x.xyz, x.yaw_deg) for x in layout.placements if x.prim == pl["obj"]), None)
        fo = (layout.params.get("floor_objects") or {}).get(pl["obj"])
        if cpl is None and fo:
            cpl = ((fo["xy"][0], fo["xy"][1], fo["z"]), fo.get("yaw_deg", 0.0))
        if cpl is None:
            out["error"] = f"drop target container {pl['obj']} not placed"
            return out
        (cx, cy, cz), cyaw = cpl
        c, s_ = math.cos(math.radians(cyaw)), math.sin(math.radians(cyaw))
        lx, ly, lz = pl["local"]
        pl = dict(pl, xyz=[cx + c * lx - s_ * ly, cy + s_ * lx + c * ly, cz + lz])
    aid = next((x.asset_id for x in layout.placements if x.prim == g["obj"]), None)
    a = assets.get(aid)
    wmax = R1.max_width() - GRASP_MARGIN_M
    out.update(kind="pick_place", obj=GT.obj_name(g["obj"]), obj_prim=g["obj"], asset_id=aid,
               size_m=list(a.size_m) if a else None, bottom_offset_m=float(a.bottom_offset_m) if a else 0.0,
               com=list(a.com) if a else [0.0, 0.0, 0.0],
               grasps=[{"kind": x.kind, "pos": list(x.pos), "approach": list(x.approach), "closing": list(x.closing),
                        "width_m": float(x.width_m), "score": float(x.score), "grasp_type": grasp_type(float(x.width_m))}
                       for x in (a.grasps if a else []) if x.width_m <= wmax and x.kind != "handle"],
               sites=[{"key": "grasp", "stance": [float(v) for v in sites[0]["stance"]]},
                      {"key": "place", "stance": [float(v) for v in sites[1]["stance"]], "xyz": [float(v) for v in pl["xyz"]],
                       "mode": mode}])
    top = task.template == "cart_to_surface"          # out of the cart basket: hand from above
    out["grasps"] = [x for x in out["grasps"] if (x["approach"][2] < -0.5) == top] or out["grasps"]
    out["grasp_mode"] = "top" if top else "side"
    gpl = next((x for x in layout.placements if x.prim == g["obj"]), None)
    if gpl is not None:                    # shelf board above the grasp / place point (s5 plan check: hand below it)
        cz = ceiling_z(scene, gpl.xyz[:2], float(gpl.xyz[2]))
        if cz is not None:
            out["sites"][0]["ceiling_z"] = cz
    cz = ceiling_z(scene, pl["xyz"][:2], float(pl["xyz"][2]))
    if cz is not None and mode == "place":
        out["sites"][1]["ceiling_z"] = cz
    if not out["grasps"]:
        out["error"] = f"{aid}: no grasp fits the {R1.EE} ({R1.max_width()} m)"
    return out


def _plan_sweep(task: TaskSpec, layout: Layout, assets: Dict[str, AssetMeta], out: dict) -> dict:
    """tool_sweep (cap_tasks._s_sweep layouts): grasp the tool from above at its best-scored top grasp of s1, then one
    stroke per bit to the goal in the pan's mouth (layout.params.targets.pan), then set the tool down where it was
    (r1pro_sweep.py; oracle_server do_sweep / do_put_down)"""
    from . import r1pro_sweep as SW
    sites = layout.params.get("sites") or []
    roles = layout.params.get("card_objs") or {}
    tgs = layout.params.get("targets") or {}      # pan: every bit's goal; d<k>: a bit's own spot (bind.pan_goals)
    goal = tgs.get("pan")
    faces = layout.params.get("tool_face") or {}   # d<k>: the side of the tool that leads (bind.tool_face / tool_lead)
    tprim = roles.get("tool")
    if not sites or tprim is None or goal is None:
        out["error"] = "tool_sweep layout without a stance, a tool or a pan goal"
        return out
    by_prim = {x.prim: x for x in layout.placements}
    tpl = by_prim.get(tprim)
    a = assets.get(tpl.asset_id) if tpl else None
    if a is None:
        out["error"] = f"tool {tprim} not placed"
        return out
    wmax = R1.max_width() - GRASP_MARGIN_M
    gr = sorted([x for x in a.grasps if x.width_m <= wmax and x.kind != "handle" and x.approach[2] < -0.5],
                key=lambda x: -float(x.score))
    if not gr:
        out["error"] = f"{a.asset_id}: no top grasp fits the {R1.EE} ({R1.max_width()} m)"
        return out
    strokes = []
    pair = layout.params.get("swept_with") or {}  # d<k> -> d<j>: goes in with d<j>'s stroke; its own one only if it was missed
    for k in range(1, 100):
        pr = roles.get(f"d{k}")
        if pr is None:
            break
        p_ = by_prim[pr]
        b = assets.get(p_.asset_id)
        strokes.append({"obj": GT.obj_name(pr), "obj_prim": pr, "asset_id": p_.asset_id,
                        "size_m": list(b.size_m) if b else [0.05, 0.05, 0.05], "goal": [float(v) for v in (tgs.get(f"d{k}") or goal)[:2]],
                        **({"with": GT.obj_name(roles[pair[f"d{k}"]])} if pair.get(f"d{k}") else {}),
                        **({"face": faces[f"d{k}"]} if faces.get(f"d{k}") else {})})
    st = [float(v) for v in sites[0]["stance"]]
    out.update(kind="tool_sweep", obj=GT.obj_name(tprim), obj_prim=tprim, asset_id=a.asset_id, size_m=list(a.size_m),
               bottom_offset_m=float(a.bottom_offset_m),
               # the oracle grasps at "com" (object frame xy); for a tool that is its best top grasp, not the mass centre
               com=[float(gr[0].pos[0]), float(gr[0].pos[1]), 0.0],
               grasps=[{"kind": x.kind, "pos": list(x.pos), "approach": list(x.approach), "closing": list(x.closing),
                        "width_m": float(x.width_m), "score": float(x.score), "grasp_type": grasp_type(float(x.width_m))}
                       for x in gr],
               grasp_mode="top", grasp_mode_r1="top", support_z=float(goal[2]),
               tool_clear_m=max(SW.TOOL_CLEAR_M, float(layout.params.get("tool_clear_m") or 0.0)),
               pinned=[GT.obj_name(x) for x in layout.params.get("pinned") or []],
               sites=[{"key": "grasp", "stance": st}], strokes=strokes)
    if layout.params.get("left_hold"):
        h = layout.params["left_hold"]
        out["hold"] = {**{k: h[k] for k in ("handle", "axis", "tilt", "side", "press_m") if k in h}, "obj": GT.obj_name(h["obj"])}
        if h.get("torso"):           # torso joints 1-4 (rad), still for the whole task
            out["torso_fix"] = dict(zip(R1.TORSO, [float(v) for v in h["torso"]]))
    if layout.params.get("pan_rim"):
        out["rim"] = layout.params["pan_rim"]
    return out


def _plan_pour(task: TaskSpec, layout: Layout, assets: Dict[str, AssetMeta], out: dict) -> dict:
    """pour (s5_layout._pour layouts): hold the source around its body, pour into the receiver, stand it back
    (r1pro_pour.py; oracle_server do_pour / do_stand_back). The pour's numbers are the planner's own step
    (bmkgen.primitives.pour_step, body grasp) with the project's tasks.pour overrides"""
    from bmkgen import primitives as PR
    sites = layout.params.get("sites") or []
    b = GT.task_bindings(task, layout)
    sid, did = b.get("obj"), b.get("container")
    sa, da = assets.get(sid), assets.get(did)
    if not sites or sa is None or da is None:
        out["error"] = "pour layout without a stance, a source or a receiver"
        return out
    if min(sa.size_m[0], sa.size_m[1]) > R1.max_width():
        out["error"] = f"{sid}: {min(sa.size_m[0], sa.size_m[1]):.3f} m wide, the {R1.EE} takes {R1.max_width()} m"
        return out
    spl, dpl = GT.placement_for(layout, sid), GT.placement_for(layout, did)
    st = PR.pour_step(sid, did, spl, dpl, assets, "body")
    fc = b.get("fluid") or {}
    for k, name in (("hold_pts", "hold_pts"), ("late_drop_m", "late_drop"), ("lip_back_m", "lip_back"),
                    ("late_drop_deg", "late_drop_deg"), ("tilt_deg", "tilt_deg")):
        if fc.get(k) is not None:
            st[name] = float(fc[k])
    sc, dc = GT.fluid_cavity(sa.usd), GT.fluid_cavity(da.usd)
    st.update(src_c=list(sc["c"]), lip_r=math.hypot(st["lip_local"][0] - sc["c"][0], st["lip_local"][1] - sc["c"][1]),
              mouth_local=[dc["c"][0], dc["c"][1], dc["mouth"]], receiver=GT.obj_name(dpl.prim))
    out.update(kind="pour", obj=GT.obj_name(spl.prim), obj_prim=spl.prim, dst_prim=dpl.prim, asset_id=sid,
               size_m=list(sa.size_m), bottom_offset_m=float(sa.bottom_offset_m), com=[0.0, 0.0, 0.0],
               grasps=[], grasp_mode="side", grasp_mode_r1="side", pour=st,
               sites=[{"key": "grasp", "stance": [float(v) for v in sites[0]["stance"]]}])
    tid = b.get("tray")
    if tid:                                # then the filled receiver, by its handle, onto the tray (tasks.pour.tray)
        ta, tpl = assets.get(tid), GT.placement_for(layout, tid)
        g = next((x for x in sorted(da.grasps, key=lambda x: -float(x.score)) if x.approach[2] < -0.9), None)
        spot = (layout.params.get("targets") or {}).get("tray_local")
        if ta is None or not ta.container_inner or g is None or spot is None:
            out["error"] = f"{did}: no top grasp, or no tray with a floor, for the tray part"
            return out
        out["tray_prim"] = tpl.prim
        # TCP height: the pads (3.7 cm above to 1.4 cm beyond the TCP) over as much of the handle as the table allows
        out["cup"] = {"obj": GT.obj_name(dpl.prim), "tray": GT.obj_name(tpl.prim), "closing": [float(v) for v in g.closing],
                      "grasp": [float(g.pos[0]) + CUP_GRASP_OUT_M, float(g.pos[1]), CUP_GRASP_Z_M], "bottom_offset_m": float(da.bottom_offset_m),
                      "size_m": list(da.size_m), "spot": [float(v) for v in spot], "floor_z": float(ta.container_inner["lo"][2])}
    return out


def add_routes(out: dict, layout: Layout) -> dict:
    """s5 nav routes into the plan sites: site i gets the route of the i-th nav stance key (pick/place: src -> grasp,
    dst -> place; nav: goal), [[x, y, yaw_deg], ...] ending at / near the site's stance (the oracle drives through it)"""
    nav = layout.params.get("_nav") or {}
    paths = nav.get("paths") or {}
    keys = nav.get("site_keys") or list((nav.get("stances") or {}).keys()) or list(paths.keys())
    for site, k in zip(out.get("sites") or [], keys):
        r = paths.get(k)
        if r:
            site["route"] = [[round(float(v), 4) for v in w] for w in r]
            site["route_key"] = k
    return out


def torso_hint(layout: Layout) -> Optional[dict]:
    """torso joints (rad, torso_joint1..4) the s5 plan check solved the grasp / place with (robots/r1pro_reach)"""
    d = ((layout.checks or {}).get("plan") or {}).get("detail") or {}
    if not d.get("torso_grasp"):
        return None
    return {"joints": list(R1.TORSO), "grasp": d.get("torso_grasp"), "place": d.get("torso_place")}


def init_deg() -> Dict[str, float]:
    return R1.deg(R1.init_joints())


def bolt_down(stage, k: int, body: str, T, obj: str, art: bool) -> None:
    """fix the root link `body` of object `obj` to the world at pose T. An articulation gets a real fixed base: the fixed
    joint carries the ArticulationRootAPI instead of the body. (12-15: with the API left on the body the joint is an outside
    constraint of a floating articulation, and the microwave jumped 0.36 deg / 1.1 mm for one step when the hand met its door.)"""
    from pxr import Gf, Sdf, UsdPhysics
    j = UsdPhysics.FixedJoint.Define(stage, f"{obj}/BmkBolt_{k}" if art else f"/World/BmkBolt_{k}")
    j.CreateBody1Rel().SetTargets([Sdf.Path(body)])
    j.CreateLocalPos0Attr(Gf.Vec3f(T.ExtractTranslation()))
    j.CreateLocalRot0Attr(Gf.Quatf(T.ExtractRotationQuat()))
    j.CreateLocalPos1Attr(Gf.Vec3f(0))
    j.CreateLocalRot1Attr(Gf.Quatf(1))
    if not art:
        return
    UsdPhysics.ArticulationRootAPI.Apply(j.GetPrim())
    j.GetPrim().AddAppliedSchema("PhysxArticulationAPI")
    for n, v in (("solverPositionIterationCount", 32), ("solverVelocityIterationCount", 4)):
        j.GetPrim().CreateAttribute("physxArticulation:" + n, Sdf.ValueTypeNames.Int).Set(v)
    ops = Sdf.TokenListOp()
    ops.deletedItems = ["PhysicsArticulationRootAPI", "PhysxArticulationAPI"]
    stage.OverridePrim(body).SetMetadata("apiSchemas", ops)


def write_task_usd(f: Path, objects_layer: str, background_ctr: str, robot_usd_ctr: str, start, task_info: dict,
                   init: Dict[str, float], layout_json: dict, bolted=()) -> Path:
    from pxr import Gf, Sdf, Usd, UsdGeom
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists():
        f.unlink()
    layer = Sdf.Layer.CreateNew(str(f))
    layer.subLayerPaths.append(str(objects_layer))
    layer.subLayerPaths.append(background_ctr)
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(stage.OverridePrim("/World"))
    task = stage.DefinePrim("/World/Task", "Scope")
    task.SetCustomDataByKey("task", {k: (json.dumps(v) if isinstance(v, (tuple, list, dict)) else v) for k, v in task_info.items()})
    robot = UsdGeom.Xform.Define(stage, "/World/Robot")
    robot.GetPrim().GetReferences().AddReference(robot_usd_ctr)
    x, y, yaw = float(start[0]), float(start[1]), float(start[2])
    robot.ClearXformOpOrder()
    pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(x, y, R1.BASE_HEIGHT_M))
    robot.AddTransformOp(opSuffix="pose").Set(pose)
    robot.GetPrim().SetCustomDataByKey("r1pro", {"start": [x, y, yaw], "base_joints": json.dumps(R1.BASE_JOINTS),
                                                 "note": "base on the virtual joints, relative to this Xform"})
    for k, (body, T, obj, art) in enumerate(bolted):       # appliances bolted down (layout.params.fixed_prims)
        bolt_down(stage, k, body, T, obj, art)
    layer.customLayerData = {"init_joint_positions_deg": init, "layout_json": json.dumps(layout_json, ensure_ascii=False),
                             "robot": "r1pro_" + ("gripper" if R1.EE == "gripper" else "wuji"), "source": "generative-sim-bmk bmk_robot_galaxea_r1pro/r1pro_task.py"}
    layer.Save()
    return f


def _bindings(task, layout, scene, assets) -> dict:
    """card bindings; the liquid sits under /World here (genie mounts the foreground at /Workspace)"""
    b = GT.card_bindings(task, layout, scene, assets)
    f = (b.get("geo") or {}).get("fluid") if isinstance(b.get("geo"), dict) else None
    if f:
        f["particles"] = f["particles"].replace("/Workspace/", "/World/", 1)
    return b


def build_layout(ctx, task: TaskSpec, layout: Layout, scene: SceneMeta, assets: Dict[str, AssetMeta],
                 card: Optional[RobotCard]) -> dict:
    p = ctx.p
    r = p.robot
    i = GT.layout_index(layout)
    name = GT.task_name(p.name, task.task_id, i)
    if layout.parent and "_" in layout.name:
        name += "_" + GT.slug(layout.name.split("_", 1)[1]).lower()
    GT.normalize(task, layout)
    objs, bolted = [], []
    for pl in layout.placements:
        a = assets.get(pl.asset_id)
        usd = a.usd if a and a.usd else next((x["path"] for x in p.assets if x["id"] == pl.asset_id), "")
        objs.append({"name": GT.obj_name(pl.prim), "asset_id": pl.asset_id, "usd": ctx.ctr(usd),
                     "xyz": [float(v) for v in pl.xyz], "yaw": float(pl.yaw_deg)})
        if pl.prim in (layout.params.get("fixed_prims") or ()):
            from pxr import Gf
            rl = GT.root_link(ctx.local(usd))
            if rl:
                Tl = Gf.Matrix4d().SetRotate(Gf.Quatd(*rl["quat_wxyz"])) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*rl["pos"]))
                To = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), float(pl.yaw_deg))) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*map(float, pl.xyz)))
                root = f"/World/Objects/{GT.obj_name(pl.prim)}"
                bolted.append((root + ("" if rl["path"] in (".", "") else "/" + rl["path"]), Tl * To, root, not rl["kinematic"]))
        phys = (layout.params.get("physics") or {}).get(GT.obj_name(pl.prim))
        if phys:
            objs[-1]["physics"] = dict(phys)
        # layout.params.pinned / fixed_prims (tool_sweep: the dustpan): kinematic / heavy root where it stands, as
        # genie_task.build_layout does (12-16: the R1 Pro task USDs did not pin anything)
        if pl.prim in (layout.params.get("pinned") or ()) or pl.prim in (layout.params.get("fixed_prims") or ()):
            objs[-1]["fixed"] = True
            objs[-1]["fixed_link"] = GT.root_link(ctx.local(usd))
            objs[-1]["fixed_kg"] = float(layout.params.get("fixed_kg") or GT.PINNED_ART_ROOT_KG)
    scene_dir = p.scene.get("genie_scene_dir", "")
    bg = p.scene.get("genie_scene_usd") or (scene_dir.rstrip("/") + "/background.usda")
    moved = layout.params.get("moved_scene_objects") or []
    freeze = GT.scene_props(ctx, bg) if p.scene.get("freeze_props") else []
    enable = GT.disabled_colliders(ctx, bg) if p.scene.get("enable_collisions") else []
    lock = GT.scene_prop_arts(ctx, bg) if p.scene.get("freeze_props") else None      # office chair, fridge door: furniture
    plates = GT.flat_plates(ctx, scene, moved) if p.scene.get("flat_supports") else []
    if plates and task.template in POUR_TEMPLATES:
        # pour: objects on a plated surface start on the plate, as in genie_task.build_layout (12-15 R1 Pro L0: an orange
        # juice bottle leaned 5 deg on the scanned counter). Other templates keep the placement their layouts were accepted with.
        on = {pt["name"]: pt["offset"] for pt in plates}
        for o, pl in zip(objs, layout.placements):
            if pl.support in on:
                o["xyz"][2] = round(o["xyz"][2] + on[pl.support], 5)
    bnd = GT.task_bindings(task, layout)
    fl = None
    if (bnd.get("fluid") or {}).get("template"):
        src = next(o for o, q in zip(objs, layout.placements) if q.prim == GT.placement_for(layout, bnd["obj"]).prim)
        fl = {"tpl": GT.fluid_template(bnd["fluid"]), "xyz": list(src["xyz"]), "yaw": src["yaw"]}
    if moved or freeze or enable or (lock and lock["roots"]) or plates or fl:
        bg = GT.write_wrapper(ctx, name, bg, moved, freeze, enable, lock, plates, R1.FLUID_PHYSICS_HZ if fl else None)
    d = ctx.out / TASK_DIR / name
    ov = p.scene.get("physics_overrides")
    files = GT.write_scene(d, objs, ctx.local(ov) if ov else None, f"bmkgen {p.name} {task.task_id} {layout.name} (R1 Pro)",
                           f"{GT.slug(p.name)}_{name}", fluid=fl)
    instr_en = (task.instructions_en or [task.task_id])[0]
    instr_zh = (task.instructions_zh or [instr_en])[0]
    own = layout.params.get("instruction") or {}          # layouts of one task may name different places
    instr_en, instr_zh = own.get("en") or instr_en, own.get("zh") or instr_zh
    start = (layout.robot_xy[0], layout.robot_xy[1], layout.robot_yaw_deg)
    info = {"task_id": task.task_id, "layout": layout.name, "instruction_en": instr_en, "instruction_zh": instr_zh,
            "robot_xy": [float(start[0]), float(start[1])], "robot_yaw_deg": float(start[2]),
            "source": "generative-sim-bmk", "project": p.name}
    f = write_task_usd(ctx.out / TASK_DIR / f"{name}.usda", ctx.ctr(str(d / "scene.usda")), f"{ASSETS_CTR}/{bg}",
                       ctx.ctr(r.get("usd", "")), start, info, init_deg(),
                       {"task_id": task.task_id, "layout": layout.name, "stances": layout.params.get("_nav", {}).get("stances")}, bolted)
    files.append(f)
    t_max_steps = int(round(task.t_max_s * R1.CONTROL_HZ))
    pl_ = add_routes(plan(task, layout, assets, scene), layout)
    th = torso_hint(layout)
    if th and pl_.get("kind") == "pick_place":
        pl_["torso_hint"] = th
    det = ((layout.checks or {}).get("plan") or {}).get("detail") or {}
    if pl_.get("kind") == "pour" and det.get("yaw") is not None:        # the grasp / pour direction s5 walked
        pl_["pour_hint"] = {k: det[k] for k in ("yaw", "flip", "dir")}
        if (det.get("cup") or {}).get("ok"):
            pl_["cup_hint"] = {k: det["cup"][k] for k in ("flip", "turn")}
    plan_path = ctx.path("s6_build", task.task_id, f"{layout.name}_plan_r1pro.json")
    plan_path.write_text(json.dumps(pl_, indent=1))
    return {"task": name, "task_id": task.task_id, "layout": layout.name, "template": task.template,
            "spec": task.card_yaml, "card_id": task.bindings.get("card_id"), "platform": r.get("platform", "r1pro_wuji"), "end_effector": R1.EE,
            "hand_cfg": R1.BOTH_GRIPPERS_CFG if pl_.get("hold") else R1.control()["hand"]["runner_cfg"],
            "video_cams": ((layout.params or {}).get("chain") or {}).get("video_cams"),
            "bindings": _bindings(task, layout, scene, assets), "robot": [float(v) for v in start],
            "arm": "right", "route": (layout.params.get("_nav") or {}).get("paths"),
            "stances": (layout.params.get("_nav") or {}).get("stances"),
            "scene_usd": _rel_assets(ctx, str(f)), "instruction": instr_en, "instruction_zh": instr_zh,
            "t_max_steps": t_max_steps, "control_hz": R1.CONTROL_HZ, "physics_hz": R1.FLUID_PHYSICS_HZ if fl else R1.PHYSICS_HZ,
            "objects": objs, "plan": str(plan_path), "files": [str(x) for x in files]}


def write_contract(path: Path, objs: List[dict], assets: Dict[str, AssetMeta]) -> Path:
    import yaml
    GT.write_contract(path, objs, assets)
    d = yaml.safe_load(path.read_text())
    for c in d["categories"].values():
        for inst in c["instances"]:
            inst["prim"] = inst["prim"].replace("/Workspace/Objects/", "/World/Objects/")
    d.update(source="generative-sim-bmk bmk_robot_galaxea_r1pro/r1pro_task.py (foreground objects, Galaxea R1 Pro + Wuji runner)",
             robot_radius_m=R1.FOOTPRINT_RADIUS_M, control_hz=R1.CONTROL_HZ, grip_nominal_n=0)
    path.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False))
    return path


def build_all(ctx, tasks: List[TaskSpec], layouts: Dict[str, List[Layout]], scene: SceneMeta,
              assets: Dict[str, AssetMeta], card: Optional[RobotCard]) -> List[dict]:
    man, objs_all = [], []
    for t in tasks:
        for L in layouts.get(t.task_id, []):
            e = build_layout(ctx, t, L, scene, assets, card)
            man.append(e)
            objs_all += e["objects"]
    contract = write_contract(ctx.out / "contract.yaml", objs_all, assets)
    for e in man:
        e["contract"] = str(contract)
    (ctx.out / MANIFEST).write_text(json.dumps(man, indent=1, ensure_ascii=False))
    return man
