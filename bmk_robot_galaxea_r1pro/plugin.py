"""create_bmk robot plugin `galaxea_r1pro`: Galaxea R1 Pro (holonomic base, 4-joint torso, 7-dof arms) with its own
right parallel gripper (default) or the Wuji Hand 2.2. The hooks are documented in create_bmk bmkgen/robot_api.py; the
interface contract of the runner / manifest / plans is docs/R1PRO.md.

    robot: {preset: r1pro}                        # R1 Pro gripper (robot/galaxea_r1pro/r1pro_gripper.usda)
    robot: {preset: r1pro, hand: wuji}            # Wuji Hand 2.2 (robot/galaxea_r1pro/r1pro_wuji.usda)
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Optional

from bmkgen.robot_api import RobotPlugin

from . import r1pro as R1

PRESET_R1PRO = {
    "kind": "r1pro",
    "sim": "r1pro_isaac",
    # kinematics: the R1 Pro URDF + the TCP of the end effector on right_arm_link7 (r1pro.py); id / platform / usd /
    # end_effector follow robot.hand (expand_robot): gripper (default) -> r1pro_gripper.usda, wuji -> r1pro_wuji.usda
    # (tools/build_r1pro_wuji.py [--ee gripper])
    "urdf": "{assets_root}/" + R1.URDF_REL,
    "mobile": True,
}

# store samplers without an IRM (create_bmk bmkgen/robots/g1_layouts.py) with the R1 Pro stance geometry: chassis
# front 0.25 m ahead of base_link, right shoulder at (-0.08, -0.17) with the torso upright; the torso leans / lowers
# the shoulder ~0.3 m forward. Base 0.30-0.45 m from the edge, item 0.42-0.66 m ahead of base_link (0.1-0.3 m into
# the surface), 0.05-0.30 m right; r1pro_reach.check decides
GEOM_R1PRO = {"ITEM_X": (0.42, 0.66), "EDGE_MIN_M": 0.29, "EDGE_MAX_M": 0.46, "ITEM_Y": (-0.30, -0.05),
              "DROP_ABOVE_RIM_M": 0.15, "CART_ITEM_X": (0.42, 0.66), "CART_SIDE_GAP_M": 0.10, "CART_WALL_M": 0.012}


class GalaxeaR1Pro(RobotPlugin):
    name = "galaxea_r1pro"
    presets = {"r1pro": PRESET_R1PRO}
    kinds = ("r1pro",)
    # the evaluate_sim_bmk R1 Pro runner (tools/r1pro/run_episode.py) runs the episodes; create_bmk builds s6 only,
    # tools/r1_accept.py is the s7-s9 equivalent
    # s10 (variants: s5's checks, then s6 task files for the eval split) and s11 (manifest, placement cards, report; reads
    # r1_accept's report for s7-s9) need no genie_sim
    sim_backends = {"r1pro_isaac": ("s6_build", "s10_variants", "s11_freeze")}
    stance_geom = {"r1pro": GEOM_R1PRO}
    oracle_server = "bmk_robot_galaxea_r1pro/oracle_server.py"
    episode_script = "tools/r1pro_episode.sh"

    # ------------------------------------------------------------------ project
    def expand_robot(self, robot: dict) -> dict:
        ee = R1.ee_of(robot)                      # gripper (no robot.hand) | wuji_hand (robot.hand: wuji); else error
        tag = "gripper" if ee == "gripper" else "wuji"
        robot.setdefault("id", f"r1pro_{tag}")
        robot.setdefault("platform", f"r1pro_{tag}")
        robot.setdefault("usd", "{assets_root}/" + (R1.USD_REL_GRIPPER if ee == "gripper" else R1.USD_REL))
        robot["end_effector"] = ee
        return robot

    def finalize_project(self, d: dict) -> dict:
        r = d.get("robot") or {}
        if r.get("kind") == "r1pro":
            d["robot"] = self.expand_robot(dict(r))     # sections written without the preset
        return d

    @staticmethod
    def _ee(robot) -> None:
        """the active end effector of the module-level R1 Pro code (tool frame, hand module, spheres)"""
        R1.set_ee(R1.ee_of(robot))

    # ------------------------------------------------------------------ s1b
    def s1b_rig(self, ctx, card, cfg) -> Optional[dict]:
        self._ee(ctx.p.robot)
        """no gripper rig in physics_tests for the Wuji hand yet (grasp tests: tools/hand_subtests.py, r1pro_hand.py):
        max width 0 -> s1b runs the object-only tests (settle, incline, roll). usd: the URDF stands in (the s1b remote
        digest hashes the rig file; nothing loads it without grasp tests)"""
        arm = next((x for x in (card.arms if card else []) if x.name.startswith("r")), None) or \
            (card.arms[0] if card and card.arms else None)
        return {"usd": ctx.ctr(ctx.p.robot.get("urdf", "")), "arm": arm.name if arm else "right", "drive_joint": "",
                "center_link": "", "base_link": "", "pad_links": [], "robot_base_link": "base_link",
                "max_width_m": 0.0, "drive_max_force": 0.0}

    # ------------------------------------------------------------------ s3
    s3_check_usd_z = False          # base_link on the floor, the virtual base joints carry the USD root

    def s3_profile(self, ctx, robot, urdf) -> Optional[dict]:
        self._ee(robot)
        return R1.profile(urdf)

    def s3_base(self, ctx, robot, card, src) -> None:
        """holonomic base on virtual joints, base_link on the floor"""
        card.mobile = bool(robot.get("mobile", True))
        card.base = "holonomic"
        card.base_height_m = float(robot.get("base_height_m", R1.BASE_HEIGHT_M))
        card.footprint_radius_m = float(robot.get("footprint_radius_m", R1.FOOTPRINT_RADIUS_M))
        src.update(mobile="code", base="code", base_height_m="code", footprint_radius_m="code")

    def s3_gripper(self, ctx, robot, side, g):
        """widths of the active end effector (gripper: r1pro_gripper, Wuji: r1pro_hand); the limit is an object
        width, s1 subtracts GRASP_MARGIN_M from a jaw opening: add it back"""
        from bmkgen import rules
        from bmkgen.schema import Gripper
        wmax = round(R1.max_width() + rules.GRASP_MARGIN_M, 4)
        grip = R1.EE == "gripper"
        gr = Gripper(kind="parallel" if grip else "dexterous", joints=g["joints"], max_width_m=wmax, min_width_m=0.0,
                     max_force_n=60.0 if grip else None, finger_length_m=None,
                     source=f"bmk_robot_galaxea_r1pro/r1pro.py hand_limits ({R1.EE})")
        return gr, {"max_width_m": wmax, "pads": [], "command": g.get("command"), "measure": {}}

    def s3_control(self, ctx, robot, prof, usd_z) -> Optional[dict]:
        return dict(R1.control(), init_state=prof.get("init", {}), platform=robot.get("platform"),
                    gripper_command={s: g.get("command") for s, g in prof["grippers"].items()},
                    base={"footprint_fb_m": list(R1.FOOTPRINT_FB), "usd_root_z": usd_z})

    def s3_fk_note(self, robot) -> Optional[str]:
        return (f"R1 Pro URDF (OmniGibson r1pro_original_mirror) + the {R1.EE} TCP; xrobot replays track it to 0.3 cm "
                "in Isaac")

    def s3_spec_sheet(self, ctx, robot, card) -> None:
        card.spec_sheet["footprint_m"] = list(R1.FOOTPRINT_M)     # [front, back, wide] around base_link (nav)

    # ------------------------------------------------------------------ s5
    def s5_setup(self, w) -> None:
        """arm + torso IK of the reference solution on the R1 Pro URDF (r1pro_reach.check); stance ring from the
        samplers' geometry: the s3 reach maps let the torso lean unconstrained (top-grasp xmax ~1.2 m -> stances up to
        1.04 m from the edge), which the plan check rejects"""
        from bmkgen import rules
        self._ee(w.ctx.p.robot)
        w.plan_model = "r1pro"
        w.cfg.update(verify_expand=False, irm=False, drive_clearance=False)
        g = GEOM_R1PRO
        w.stance_dist = (round(w.fp.front + rules.ROBOT_START_CLEARANCE_M, 3), g["EDGE_MAX_M"])
        w.zone_r = (w.stance_dist[0] + 0.05, max(g["ITEM_X"][1], w.stance_dist[0] + 0.10))
        w.ctx.log(f"[s5] plan check: R1 Pro arm + torso IK (galaxea_r1pro r1pro_reach.py); stance to edge {w.stance_dist} m")

    def s5_plan_check(self, w, task, L) -> Optional[dict]:
        """grasp / place reach with arm + torso IK at the s5 stances (r1pro_reach.check). detail.kind: grasp_reach,
        grasp_body, grasp_margin, place_reach, no_grasp, unsupported, crash"""
        from . import r1pro_reach, r1pro_task
        try:
            p = r1pro_task.plan(task, L, w.metas(), w.meta)
            if p.get("error"):
                unsupported = task.template not in r1pro_task.PLAN_TEMPLATES
                ok = unsupported and not w.cfg.get("reject_unsupported")
                return {"ok": bool(ok), "detail": {"model": "r1pro_arm_torso_ik", "plannable": False,
                                                   "kind": "unsupported" if unsupported else "no_grasp",
                                                   "unsupported": unsupported, "error": p["error"][:300]}}
            if p.get("kind") == "chain":         # the whole arm path of every leg (oracle_chain.solve)
                import os
                from . import oracle_chain
                from .oracle_server import Robot
                os.environ.setdefault("R1PRO_URDF", str(w.ctx.local(w.card.urdf)))
                r = oracle_chain.solve(Robot(), p)
                return {"ok": bool(r["ok"]), "detail": {"model": "r1pro_chain_path", "plannable": bool(r["ok"]), "kind": "chain",
                                                        "unsupported": False, "error": "" if r["ok"] else f"arm path: {r}"[:300], **r}}
            if p.get("kind") == "serve":         # the arm path of all four parts (oracle_serve.dry)
                import os
                from . import oracle_serve
                from .oracle_server import Robot
                os.environ.setdefault("R1PRO_URDF", str(w.ctx.local(w.card.urdf)))
                r = oracle_serve.dry(Robot(), p)
                return {"ok": bool(r["ok"]), "detail": {"model": "r1pro_serve_path", "plannable": bool(r["ok"]), "kind": "serve",
                                                        "unsupported": False, "error": "" if r["ok"] else f"arm path: {r}"[:300], **r}}
            if p.get("kind") == "nav":
                return {"ok": True, "detail": {"model": "r1pro_arm_torso_ik", "plannable": True, "kind": "nav",
                                               "unsupported": False, "error": ""}}
            pl = next(x for x in L.placements if x.prim == p["obj_prim"])
            To = r1pro_reach.planar_T(pl.xyz[0], pl.xyz[1], math.radians(pl.yaw_deg), pl.xyz[2])
            if p.get("kind") == "tool_sweep":          # r1pro_sweep: tool grasp + every stroke
                from . import r1pro_sweep
                from bmkgen import genie_task as GT
                objs = {GT.obj_name(x.prim): (x.xyz[0], x.xyz[1], math.radians(x.yaw_deg)) for x in L.placements}
                r = r1pro_sweep.check(w.card.urdf, p, To, objs)
                return {"ok": bool(r["ok"]), "detail": {**r, "plannable": bool(r["ok"]), "unsupported": False, "error": ""}}
            if p.get("kind") == "pour":                # r1pro_pour: grasp + the whole pour walked row by row
                from . import r1pro_pour
                q = next(x for x in L.placements if x.prim == p["dst_prim"])
                Td = r1pro_reach.planar_T(q.xyz[0], q.xyz[1], math.radians(q.yaw_deg), q.xyz[2])
                r = r1pro_pour.check(w.card.urdf, p, To, Td, jitter_m=float(w.cfg.get("r1pro_jitter_m", r1pro_reach.JITTER_M)))
                if r["ok"] and p.get("cup"):
                    t = next(x for x in L.placements if x.prim == p["tray_prim"])
                    Tt = r1pro_reach.planar_T(t.xyz[0], t.xyz[1], math.radians(t.yaw_deg), t.xyz[2])
                    c = r1pro_pour.check_cup(w.card.urdf, p, To, Td, Tt, jitter_m=float(w.cfg.get("r1pro_jitter_m", r1pro_reach.JITTER_M)))
                    r = dict(r, cup=c, ok=bool(c["ok"]), **({} if c["ok"] else {"kind": c["kind"]}))
                return {"ok": bool(r["ok"]), "detail": {**r, "plannable": bool(r["ok"]), "unsupported": False, "error": ""}}
            r = r1pro_reach.check(w.card.urdf, p, To, jitter_m=float(w.cfg.get("r1pro_jitter_m", r1pro_reach.JITTER_M)))
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "detail": {"model": "r1pro_arm_torso_ik", "plannable": False, "kind": "crash",
                                            "unsupported": False, "error": f"{type(e).__name__}: {e}"[:300]}}
        return {"ok": bool(r["ok"]), "detail": {**r, "plannable": bool(r["ok"]), "unsupported": False, "error": ""}}

    def s5_accept_check(self, w, task, L) -> Optional[dict]:
        """layout.curobo_prefilter (off by default): pre (= true) | replay | plan | path | both. Every layout about to be
        accepted (serially, in s5 _fold; the parallel sampling workers never start cuRobo) is pre-planned by
        s5_curobo.py in the cuRobo venv (env CUROBO_PYTHON / layout.curobo_python / site paths.curobo_python): the
        reference solution replayed kinematically (no grasp plan / grasp cost > s5_curobo.GCOST_MAX rejects:
        curobo_replay), and with pre its approach to the pre-grasp checked against the scene + cart + objects (deeper
        than s5_curobo.PATH_PEN_M rejects: curobo_path); plan / path / both add the MotionGen segment plans / all
        replayed phases (they reject successful layouts too). 12-08: PLC-1 28 -> 50 %, PLC-2 36 -> 55 %, GRS-3 29 -> 67 %
        reference-solution success, 0/21 good layouts rejected. Worker log <out>/s5_curobo_worker.log; a worker failure
        never rejects. None = keep, else the failed plan check to store"""
        if not w.cfg.get("curobo_prefilter") or getattr(w, "plan_model", "g2") != "r1pro":
            return None
        d = ((L.checks or {}).get("plan") or {}).get("detail") or {}
        if d.get("kind") == "nav" or not d.get("torso_grasp"):
            return None
        from . import r1pro_task
        p = r1pro_task.plan(task, L, w.metas(), w.meta)
        if p.get("error") or p.get("kind") != "pick_place":
            return None
        r = self._curobo(w, L, p, dict(d))
        L.checks["plan"]["detail"]["curobo"] = r.get("curobo")
        if r["ok"]:
            return None
        return {"ok": False, "detail": {**r, "plannable": False}}

    def _curobo(self, w, L, p: dict, r: dict) -> dict:
        import time as _time
        from bmkgen import sitecfg
        from . import s5_curobo
        if getattr(w, "_curobo", None) is None:
            py = w.cfg.get("curobo_python") or sitecfg.path("curobo_python")
            w._curobo = s5_curobo.Client(py, str(w.ctx.out / "s5_curobo_worker.log"), log=w.ctx.log,
                                         urdf=w.ctx.local(w.card.urdf))     # this host's path (remote s5: mapped)
        metas = w.metas()
        raw = getattr(w.ctx.p, "raw", None) or {}

        def usd_of(aid):
            a = metas.get(aid)
            return (a.usd if a and a.usd else next((x["path"] for x in w.ctx.p.assets if x["id"] == aid), ""))
        objs = [{"name": pl.prim.rsplit("/", 1)[-1], "usd": usd_of(pl.asset_id), "xyz": [float(v) for v in pl.xyz],
                 "yaw": float(pl.yaw_deg)} for pl in L.placements]
        for prim, fo in (L.params.get("floor_objects") or {}).items():
            if any(o["name"] == prim.rsplit("/", 1)[-1] for o in objs):
                continue
            objs.append({"name": prim.rsplit("/", 1)[-1], "usd": usd_of(fo.get("asset_id")),
                         "xyz": [float(fo["xy"][0]), float(fo["xy"][1]), float(fo.get("z", 0.0))],
                         "yaw": float(fo.get("yaw_deg", 0.0))})
        plan = dict(p, torso_hint={"joints": list(R1.TORSO), "grasp": r.get("torso_grasp"), "place": r.get("torso_place")},
                    _path=str(w.ctx.art / "s6_build" / p.get("task_id", "t") / f"{L.name}_plan_r1pro.json"))
        t0 = _time.time()
        mode = str(w.cfg.get("curobo_prefilter"))
        if mode.lower() in ("true", "1", "yes", "on"):
            mode = "pre"
        res = w._curobo.check({"plan": plan, "objects": objs, "bg_usd": (raw.get("scene") or {}).get("usd"),
                               "path_map": [list(x) for x in w.ctx.p.path_map], "mode": mode})
        summ = {"ok": bool(res.get("ok", True)), "plan_ok": res.get("plan_ok"), "path_ok": res.get("path_ok"),
                "reasons": (res.get("reasons") or [])[:8], "error": res.get("error", "")[:200],
                "secs": round(_time.time() - t0, 2), "mode": mode, "oracle": res.get("oracle")}
        out = dict(r, curobo=summ)
        if res.get("error"):
            return out
        replay_bad = any(x.startswith("replay:") for x in res.get("reasons") or [])
        bad_plan = res.get("plan_ok") is False and mode in ("plan", "both")
        bad_path = res.get("path_ok") is False and mode in ("pre", "path", "both")
        if replay_bad or bad_plan or bad_path:
            out.update(ok=False, kind="curobo_replay" if replay_bad else ("curobo_plan" if bad_plan else "curobo_path"))
        return out

    # ------------------------------------------------------------------ s6
    def s6_build(self, ctx, tasks, keep, scene, assets, card, errors) -> Optional[dict]:
        """one task USD per layout for evaluate_sim_bmk's R1 Pro runner + manifest_r1pro.json + the reference-solution
        plans (r1pro_task.py, docs/R1PRO.md); episodes run through tools/r1_accept.py"""
        from . import r1pro_task
        self._ee(ctx.p.robot)
        man = r1pro_task.build_all(ctx, tasks, keep, scene, assets, card)
        subprocess.run(["chmod", "-R", "a+rwX", str(ctx.out)], check=False)
        for k, v in errors.items():
            ctx.review.add(f"s6.{k}", "s6_build", f"layout not built: {v}", source="code")
        bad = [m["task"] for m in man if json.loads(Path(m["plan"]).read_text()).get("error")]
        ctx.log(f"[s6] {len(man)} R1 Pro task USDs for {sum(1 for t in tasks if keep[t.task_id])} specs; {len(errors)} "
                f"layouts failed; {len(bad)} without a reference-solution plan")
        return {"ok": bool(man), "r1pro_tasks": len(man), "failed": errors, "no_plan": bad, "tasks": [m["task"] for m in man]}

    def build_variant(self, ctx, task, layout, scene, assets, card) -> dict:
        """s10: task USD + plan of one eval variant, the manifest entry goes to manifest_variants.json"""
        from . import r1pro_task
        self._ee(ctx.p.robot)
        return r1pro_task.build_layout(ctx, task, layout, scene, assets, card)

    # ------------------------------------------------------------------ export
    def export(self, project_path: str, task_id: str, **kw) -> dict:
        from . import r1pro_export
        from bmkgen.pipeline import Project
        self._ee(Project.load(project_path).robot)
        return r1pro_export.build(project_path, task_id, **kw)


PLUGIN = GalaxeaR1Pro()
