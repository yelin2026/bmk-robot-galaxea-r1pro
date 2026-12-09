"""Failure detection + re-grasp for the R1 Pro reference solution (bmk_robot_galaxea_r1pro/oracle_server.py), kept as an outer layer
over its step machine (mixin of Oracle): scripted expert solutions commonly retry a failed grasp once or twice.

Checks run at the step boundaries of the plan (the runner executes whole action chunks, so obs arrive between chunks):
  A  before 'carry'  (close + lift done, hand still over the grasp spot)
       not_lifted : object rose < LIFT_MIN_FRAC x LIFT
       rotated    : object tilted > TILT_MAX_DEG from its pre-grasp z axis (put back down first, then released)
  B  before 'nav' to the place stance (carry done)
       dropped    : object moved > DROP_M relative to the tool since check A
  C  before 'place' (at the place stance)
       dropped    : same; regrasp only when the object lies near its start spot (drives back to the grasp stance)
On a failure: open the hand, back off (straight up / back along the approach / up out of the cart), let the object
settle, re-plan the grasp from the object's current pose (plan_grasp / do_grasp unchanged) and run it again, at most
MAX_REGRASP times. Gives up (stands still, the judge decides) when the object is on the floor, has fallen over, is far
from any stance it can be re-grasped from, or no grasp is reachable. Judging is unchanged.
Every event goes to the oracle log (msg 'regrasp ...', fields regrasp / reason / stage) and to <log dir>/oracle_summary.json.

env ORACLE_REGRASP: max re-grasps (default 2; 0 = off, identical to the plain oracle)
"""
import json
import math
import os

import numpy as np

MAX_REGRASP = int(os.environ.get("ORACLE_REGRASP", "2"))
LIFT_MIN_FRAC = 0.5            # check A: object must rise at least half of the lift
TILT_MAX_DEG = 35.0            # check A: tilt of the object axis in the hand (place levels smaller tilts)
DROP_M = 0.05                  # checks B / C: object displacement relative to the tool
FLOOR_Z = 0.20                 # object centre below this: on the floor, not re-graspable
FALLEN_DEG = 40.0              # settled object axis vs its start axis: fallen over, the grasp rule assumes upright
NEAR_START_M = 0.30            # check C: the dropped object must lie this close to its start xy to drive back
BACKOFF_UP = 0.10              # m straight up after opening
BACKOFF_BACK = 0.10            # m back along the approach (side grasp / under a shelf board)
SETTLE_S = 0.8
BAD_YAW_DEG, BAD_YAW_PEN = 20.0, 0.02   # re-grasp: candidates near a failed approach yaw cost this much more


def _ang(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


class RegraspMixin:
    """needs Oracle: p, log, obj_T, tool_world, Tbase, qnow, straight, emit_path, emit_joints, hand, rob, gt, gplan,
    g_obj0, plan_steps, k, queue, container"""

    # ------------------------------------------------------------------ bookkeeping
    def _rg_init(self):
        if not hasattr(self, "_rg"):
            self._rg = {"regrasps": 0, "events": [], "gave_up": None, "checks": 0, "last_key": None,
                        "obj_start": None, "z_axis_start": None}
        return self._rg

    def rg_summary(self, **extra):
        rg = self._rg_init()
        s = {"regrasp_max": MAX_REGRASP, "regrasps": rg["regrasps"], "events": rg["events"], "gave_up": rg["gave_up"],
             **extra}
        f = getattr(self, "logf", None)
        if f is not None and getattr(f, "name", None):
            try:
                with open(os.path.join(os.path.dirname(os.path.abspath(f.name)), "oracle_summary.json"), "w") as o:
                    json.dump(s, o, indent=1, default=str)
            except Exception:   # noqa: BLE001
                pass
        return s

    def _rg_event(self, obs, stage, reason, action, **kv):
        rg = self._rg_init()
        ev = {"t": obs.get("t"), "stage": stage, "reason": reason, "action": action, "regrasp": rg["regrasps"], **kv}
        rg["events"].append(ev)
        self.log(f"regrasp check {stage}: {reason} -> {action} ({kv})", regrasp_event=ev)
        self.rg_summary()

    def rg_note_start(self, obs):
        """object pose at the very start (before anything touched it)"""
        rg = self._rg_init()
        if rg["obj_start"] is None and self.p.get("obj"):
            To = self.obj_T(obs)
            rg["obj_start"], rg["z_axis_start"] = To[:3, 3].copy(), To[:3, 2].copy()
            self.rg_summary()

    # ------------------------------------------------------------------ hook called by Oracle.step
    def regrasp_hook(self, obs, kind, arg):
        """True when it changed the plan (the caller loops again)"""
        if kind == "regrasp_settle":
            self.k += 1
            return True
        if kind == "regrasp_verify":
            self.k += 1
            if not self.rg_verify(obs):
                self.plan_steps[self.k:] = [("hold", None)]     # stand still, the judge decides
            return True
        if MAX_REGRASP <= 0 or self.p.get("kind") == "nav" or not getattr(self, "gt", None) or self.policy != "oracle":
            return False
        stage = None
        if kind == "carry":
            stage = "A"
        elif kind == "nav" and arg.get("key") == "place" and not getattr(self, "_nav_tries", {}).get("place"):
            stage = "B"
        elif kind == "place":
            stage = "C"
        if stage is None:
            return False
        key = (stage, self.k, len(self.plan_steps), self._rg_init()["regrasps"])
        if self._rg["last_key"] == key:
            return False
        self._rg["last_key"] = key
        self._rg["checks"] += 1
        reason, info = self._rg_check(obs, stage)
        if reason is None:
            if stage == "A":
                self._T_ho_A = np.linalg.inv(self.tool_world(obs, self.gt)) @ self.obj_T(obs)
            return False
        return self._rg_recover(obs, stage, reason, info)

    def _rg_check(self, obs, stage):
        To = self.obj_T(obs)
        Tt = self.tool_world(obs, self.gt)
        if stage == "A":
            z0 = float(self.g_obj0[2])
            rise = float(To[2, 3]) - z0
            LIFT = float(getattr(self, "LIFT_M", 0.12))   # oracle_server_r1pro.LIFT
            z_ref = getattr(self, "z_start", None)
            tilt = _ang(To[:3, 2], z_ref) if z_ref is not None else 0.0
            info = {"rise_m": round(rise, 3), "tilt_deg": round(tilt, 1),
                    "dist_m": round(float(np.linalg.norm(To[:3, 3] - Tt[:3, 3])), 3)}
            self.log(f"regrasp check A: object rose {rise:.3f} m, tilt {tilt:.1f} deg", **info)
            if rise < LIFT_MIN_FRAC * LIFT:
                return "not_lifted", info
            if tilt > TILT_MAX_DEG:
                return "rotated", info
            return None, info
        T_ho_A = getattr(self, "_T_ho_A", None)
        if T_ho_A is None:
            return None, {}
        T_ho = np.linalg.inv(Tt) @ To
        dp = float(np.linalg.norm(T_ho[:3, 3] - T_ho_A[:3, 3]))
        rot = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(T_ho_A[:3, :3].T @ T_ho[:3, :3]) - 1) / 2))))
        info = {"slip_m": round(dp, 3), "rot_deg": round(rot, 1), "obj_z": round(float(To[2, 3]), 3)}
        self.log(f"regrasp check {stage}: object moved {dp:.3f} m / {rot:.1f} deg in the hand since check A", **info)
        if dp > DROP_M:
            return "dropped", info
        return None, info

    # ------------------------------------------------------------------ recovery
    def _rg_give_up(self, obs, stage, reason, why, info):
        self._rg["gave_up"] = {"stage": stage, "reason": reason, "why": why}
        self._rg_event(obs, stage, reason, f"give up: {why}", **info)

    def _rg_recover(self, obs, stage, reason, info):
        rg = self._rg
        if rg["regrasps"] >= MAX_REGRASP:
            self._rg_give_up(obs, stage, reason, f"{MAX_REGRASP} re-grasps used", info)
            return False                     # plain oracle behaviour from here on
        To = self.obj_T(obs)
        if stage in ("B", "C") and float(To[2, 3]) < FLOOR_Z:
            self._rg_give_up(obs, stage, reason, "object on the floor", info)
            return False
        g_site = next(s for s in self.p["sites"] if s["key"] == "grasp")
        far = False
        if stage == "C":
            st = rg["obj_start"] if rg["obj_start"] is not None else self.g_obj0
            d0 = float(np.linalg.norm(To[:2, 3] - np.asarray(st[:2])))
            if d0 > NEAR_START_M:
                self._rg_give_up(obs, stage, reason, f"object {d0:.2f} m from its start spot", info)
                return False
            far = True
        rg["regrasps"] += 1
        gp = getattr(self, "gplan", None) or {}
        if gp.get("yaw") is not None:
            byaw = math.atan2(self.Tbase(obs)[1, 0], self.Tbase(obs)[0, 0])
            rg.setdefault("bad", []).append((gp.get("mode"), byaw + math.radians(gp["yaw"])))
        out = []
        qa = {k: v for k, v in self.qnow(obs).items() if k in self.rob.arm + self.rob.torso}
        if reason == "rotated" and stage == "A":
            pb = self._rg_put_back(obs, qa)
            if pb:
                out += pb
                qa = self.arm_q()                 # the back-off starts where the put-back ends (commanded)
        out.append(self.hand(self.gt, "open", 0.6))
        out += self._rg_backoff(obs, qa)
        hold = [list(obs["base_pose"])] * int(SETTLE_S * 30)
        out.append({"base": hold})
        self.queue += out
        # re-plan: drop the rest of this grasp (carry when at A), settle, grasp again (do_grasp re-plans from the
        # object's current pose and re-inserts grasp_in + carry)
        if stage == "A" and self.plan_steps[self.k][0] == "carry":
            del self.plan_steps[self.k]
        new = [("regrasp_settle", None), ("regrasp_verify", None)]
        if far:
            new += [("nav", g_site)]
            self._nav_tries = {k_: v for k_, v in getattr(self, "_nav_tries", {}).items() if k_ not in ("grasp", "place")}
            new += [("grasp", None), ("nav", next(s for s in self.p["sites"] if s["key"] == "place"))]
        else:
            new += [("grasp", None)]
        for i, s in enumerate(new):
            self.plan_steps.insert(self.k + i, s)
        self._T_ho_A = None
        self.gt_prev, self.gt = self.gt, None   # not carrying (nav tucks / slow speed off)
        self._tucked = True                     # the back-off pose is safe; a tuck sweep could hit the cart / shelf
        self._rg_event(obs, stage, reason, f"re-grasp {rg['regrasps']}/{MAX_REGRASP}", **info)
        return True

    def rg_cand_pen(self, mode, yaw_world):
        """grasp candidate cost added on a re-grasp: an approach within BAD_YAW_DEG of one that already failed is ranked
        behind the others (it would most likely fail the same way), still usable when nothing else is reachable"""
        n = sum(1 for m_, y_ in self._rg_init().get("bad", [])
                if m_ == mode and abs((math.degrees(yaw_world - y_) + 180.0) % 360.0 - 180.0) < BAD_YAW_DEG)
        # only after the same approach failed twice: a first miss is mostly the path, not the direction (12-08 PLC-2
        # L2/L7: the first grasp-in fell back to the open-loop path and missed, the retry at the same yaw 90 lifted the
        # can; switched to yaw 120 the side release swept the slot neighbour)
        return BAD_YAW_PEN if n >= 2 else 0.0

    def rg_verify(self, obs):
        """after settling: give up when the object cannot be re-grasped from here"""
        To = self.obj_T(obs)
        rg = self._rg
        za = rg["z_axis_start"] if rg["z_axis_start"] is not None else np.array([0, 0, 1.0])
        tilt = _ang(To[:3, 2], za)
        info = {"obj": np.round(To[:3, 3], 3).tolist(), "tilt_deg": round(tilt, 1)}
        if float(To[2, 3]) < FLOOR_Z:
            self._rg_give_up(obs, "settle", "after_release", "object on the floor", info)
            return False
        if tilt > FALLEN_DEG:
            self._rg_give_up(obs, "settle", "after_release", f"object fell over ({tilt:.0f} deg)", info)
            return False
        self.log(f"regrasp: object settled at {info['obj']}, tilt {tilt:.1f} deg, re-planning the grasp", **info)
        return True

    def _rg_put_back(self, obs, qa):
        """rotated in the hand at check A: lower the object back onto its support before opening"""
        To = self.obj_T(obs)
        down = max(0.0, float(To[2, 3]) - float(self.g_obj0[2]) - 0.005)
        if down < 0.01:
            return []
        T0 = self.rob.fk(self.gt, dict(self.rob.q_rest, **qa))
        T1 = T0.copy()
        T1[2, 3] -= down
        qs, w = self.straight(obs, self.gt, T0, T1, qa)
        if not qs or w > 0.02:
            self.log(f"regrasp: put back down not reachable (worst {w:.3f}), releasing in the air")
            return []
        return [self.emit_path([{k: q[k] for k in self.rob.arm} for q in qs], down * 2.0)]

    def _rg_backoff(self, obs, qa):
        """open hand away from the object: straight up (top grasp, out of a cart: above its rim) or back along the
        approach first (side grasp, under a shelf board), torso allowed; the reachable prefix is used"""
        T0 = self.rob.fk(self.gt, dict(self.rob.q_rest, **qa))     # base frame, from the measured joints
        Tbase = self.Tbase(obs)
        ap_b = T0[:3, 2]                                              # tool z = approach (base frame)
        top = ap_b[2] < -0.7
        ceil = next((st.get("ceiling_z") for st in self.p.get("sites", []) if st.get("key") == "grasp"), None)
        legs, T_from, q_from = [], T0, qa
        if not top or ceil is not None:
            back = np.array([ap_b[0], ap_b[1], 0.0])
            if np.linalg.norm(back) < 1e-3:                          # straight down approach under a board: towards the robot
                back = np.array([T0[0, 3], T0[1, 3], 0.0])
            T1 = T_from.copy()
            T1[:3, 3] -= back / max(1e-6, np.linalg.norm(back)) * BACKOFF_BACK
            legs.append(T1)
            T_from = T1
        up = BACKOFF_UP if ceil is None else 0.03
        cont = self.container(obs, self.obj_T(obs)[:3, 3]) if ceil is None else None
        T2 = T_from.copy()
        if cont is not None:                                        # out of the basket: hand above the rim
            rim_b = float((np.linalg.inv(Tbase) @ np.array([0, 0, cont[4], 1.0]))[2])
            T2[2, 3] = max(T2[2, 3] + up, rim_b + 0.15)
        else:
            T2[2, 3] += up
        legs.append(T2)
        out, T_prev, q_prev = [], T0, qa
        for T in legs:
            qs, w = self.straight(obs, self.gt, T_prev, T, q_prev, with_torso=True)
            if not qs:
                break
            if w > 0.01:                                             # keep the prefix that still follows the line
                keep = []
                for q in qs:
                    p = self.rob.fk(self.gt, dict(self.rob.q_rest, **q))[:3, 3]
                    seg = T[:3, 3] - T_prev[:3, 3]
                    u = float(np.clip((p - T_prev[:3, 3]) @ seg / max(1e-9, seg @ seg), 0, 1))
                    if np.linalg.norm(p - (T_prev[:3, 3] + u * seg)) > 0.02:
                        break
                    keep.append(q)
                self.log(f"regrasp back-off: line not fully reachable (worst {w:.3f}), {len(keep)}/{len(qs)} steps")
                qs = keep
                if not qs:
                    break
            out.append(self.emit_path(qs, float(np.linalg.norm(T[:3, 3] - T_prev[:3, 3])) * 1.5))
            T_prev, q_prev = self.rob.fk(self.gt, dict(self.rob.q_rest, **qs[-1])), qs[-1]
            if w > 0.01:
                break
        self.log(f"regrasp back-off: {'top' if top else 'side'} grasp, {len(out)} legs, tool "
                 f"{np.round(T0[:3, 3], 3).tolist()} -> {np.round(T_prev[:3, 3], 3).tolist()} (base frame)")
        return out
