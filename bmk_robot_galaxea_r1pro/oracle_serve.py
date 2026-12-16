"""Reference solution of create_bmk template serve_hot_drink (plan kind "serve") on the Galaxea R1 Pro + parallel gripper:
pull the microwave door open, take the cup out and stand it on the counter, push the door shut, take the cup again from
above and set it down on a low table across the room.

Parts 1-3 use the level hand along serve_path (shared with the offline search tools/microwave/lobby_plan.py); every arm
motion is continuation IK from a given start posture, solved again in the episode from the measured base and cup. Part 4 is
one leg of oracle_chain (hand straight down). Postures change only at `hub`, a free spot away from counter and chairs.

plan["serve"] = {"art": {"xyz", "yaw_deg"}, "top": counter z, "cup": name, "spot": [x, y] (front frame),
  "start", "hub", "q_ready", "open": {"stance", "q0", "cam"}, "close": {"stance", "q0", "cam", "shut"},
  "routes": {"start>hub", "hub>open", "open>hub", "hub>close", "close>hub": [[x, y, yaw_deg], ...]}}
plan["legs"] = [the last leg] (oracle_chain)"""
from __future__ import annotations

import math
import os

import numpy as np

from bmk_robot_galaxea_r1pro import oracle_chain as OC, serve_path as SP

JAW_S = 1.0


def runs(ws):
    """consecutive waypoints of one motion"""
    out = []
    for w in ws:
        if out and out[-1][0]["run"] == w["run"]:
            out[-1].append(w)
        else:
            out.append([w])
    return out


def solve_part(rob, ws, Tf, top, cam, T_base, q0):
    """continuation IK along waypoints from posture q0; -> (Path, [joints of every waypoint group])"""
    Tbi = np.linalg.inv(T_base)
    P = OC.Path(rob, dict(rob.q_rest, **q0), Tbi @ SP.tool_T(ws[0], Tf, top, cam))
    q, pe, re = rob.ik_local("power", P.T, P.q, True)
    P.q, P.worst = q, pe + math.radians(re) * 0.1
    out = []
    for r in runs(ws[1:]):
        qs = []
        for w in r:
            qs += P.line(Tbi @ SP.tool_T(w, Tf, top, cam), f"{w['part']}:{w['name']}")[0]
        out.append((r, qs))
    return P, out


def dry(rob, plan):
    """the whole arm path with the planned poses (s5 plan check): {"ok", "worst", "jump", "where", "parts"}"""
    rob.chain("power")
    if rob.sv is None:
        from bmk_robot_galaxea_r1pro import r1pro_reach as RR
        rob.sv = RR.Solver(rob.urdf)
    s = plan["serve"]
    Tf = SP.front_frame(s["art"]["xyz"], s["art"]["yaw_deg"])
    res = {}
    for k, ws in (("open", SP.open_part() + SP.cup_part(s["cup_front"], s["spot"])), ("close", SP.close_part(s["close"]["shut"]))):
        P, _ = solve_part(rob, ws, Tf, s["top"], s[k]["cam"], OC.planar(*s[k]["stance"]), s[k]["q0"])
        res[k] = {"worst": round(P.worst, 4), "jump": round(P.jump, 3), "where": P.where}
    leg = plan["legs"][0]
    r = OC.dry_leg(rob, leg, 0, dict(rob.q_rest, **s["q_ready"]), "leg")
    res["carry"] = {k: r[k] for k in ("worst", "jump", "where", "near")}
    w = max(res.values(), key=lambda x: (x["worst"] > OC.OK_ERR_M or x["jump"] > OC.OK_JUMP, x["worst"]))
    return {"ok": bool(all(x["worst"] < OC.OK_ERR_M and x["jump"] < OC.OK_JUMP for x in res.values()) and r["near"] < .02),
            "worst": w["worst"], "jump": w["jump"], "where": w["where"], "parts": res}


def make_oracle(Oracle):
    from bmk_robot_galaxea_r1pro.oracle_server import CTRL_HZ, wrap_deg  # noqa: F401
    Chain = OC.make_oracle(Oracle)

    class ServeOracle(Chain):
        def go(self, obs, route, held=False):
            obs = yield from self.drive(obs, route[-1], route, held)
            return obs

        def follow(self, obs, ws, cam, q0):
            """level-hand waypoints from posture q0 (already commanded), solved from the measured base"""
            s = self.p["serve"]
            Tf = SP.front_frame(s["art"]["xyz"], s["art"]["yaw_deg"])
            H = self.rob.H
            P, groups = solve_part(self.rob, ws, Tf, s["top"], cam, self.Tbase(obs), q0)
            self.log(f"{ws[0]['part']}: {len(ws)} waypoints, worst {P.worst:.4f} m, jump {P.jump:.2f} ({P.where})")
            jaw = ws[0]["jaw"]
            obs = yield self.jaw(jaw, .4)
            obs = yield self.rows([{k: P_q for k, P_q in groups[0][1][0].items()}] if groups[0][1] else [], .3)
            for r, qs in groups:
                w = r[-1]
                self.phase = f"{w['part']}:{w['run']}"
                if w["jaw"] != jaw:
                    jaw = w["jaw"]
                    if len(r) == 1 and len(qs) <= 1:           # the hand stays, the jaw moves
                        obs = yield self.jaw(jaw, JAW_S)
                        obs = yield self.wait(OC.WAIT_S)
                        self.log(f"{self.phase}: fingers {[round(self.qnow(obs)[j], 4) for j in H.FINGER_JOINTS]}")
                        continue
                    obs = yield self.jaw(jaw, .5)
                if qs:
                    obs = yield self.rows(qs, max(.3, 1.3 * len(qs) * OC.STEP_M / w["v"]))
            self.path.q = dict(P.q)
            return obs

        def tip_over(self, g):
            """negative control: the cup is lifted, then turned on its side over the counter"""
            cmd, z0 = next(g), None
            while True:
                obs = yield cmd
                z = float(self.obj_T(obs)[2, 3])
                z0 = z if z0 is None else z0
                if z > z0 + .08:
                    break
                cmd = g.send(obs)
            self.phase = "tip_over"
            self.log(f"negative control: the cup is turned over, {z - z0:.3f} m above the counter")
            j = os.environ.get("R1PRO_SERVE_TIP_JOINT") or "right_arm_joint7"
            lo, hi = self.rob.lim[j] if hasattr(self.rob, "lim") else (-1.5, 1.5)
            q = float(self.qnow(obs)[j])
            yield self.emit_joints({j: q + 1.5 if hi - q > q - lo else q - 1.5}, speed=1.5, min_s=1.2)
            for _ in range(8):
                yield self.wait(.5)

        def cup_front(self, obs):
            s = self.p["serve"]
            Tf = SP.front_frame(s["art"]["xyz"], s["art"]["yaw_deg"])
            return (np.linalg.inv(Tf) @ np.array([*self.obj_T(obs)[:3, 3], 1.0]))[:2]

        def script(self, obs):
            s = self.p["serve"]
            self.p["obj"] = s["cup"]
            rt = {k: [list(p) for p in v] for k, v in s["routes"].items()}
            seed = int(os.environ.get("R1PRO_CHAIN_SEED") or 0)
            if seed:                                         # same spread as oracle_chain.jitter
                rng = np.random.default_rng(1000 + seed)
                for k in ("hub>open", "hub>close"):
                    rt[k][-1] = (np.array(rt[k][-1]) + rng.uniform(-1, 1, 3) * [.01, .01, 1.0]).tolist()
            q_ready = {k: float(v) for k, v in s["q_ready"].items()}
            for leg in self.p["legs"]:
                leg["grasp_route"], leg["place_route"] = [list(p) for p in leg["grasp_route"]], [list(p) for p in leg["place_route"]]
            self.p["q_ready"] = q_ready
            self.phase = "to_hub"
            obs = yield self.emit_joints(q_ready, speed=.7, min_s=2.0)
            self.path = OC.Path(self.rob, dict(self.rob.q_rest, **q_ready), OC.tool(OC.READY, OC.down(OC.JAW0)))
            obs = yield from self.go(obs, rt["start>hub"])
            self.phase = "to_microwave"
            obs = yield self.emit_joints(dict(s["open"]["q0"]), speed=.7, min_s=1.0)
            obs = yield self.jaw(SP.HANDLE_JAW, .4)
            obs = yield from self.go(obs, rt["hub>open"])
            obs = yield from self.follow(obs, SP.open_part(), s["open"]["cam"], s["open"]["q0"])
            q1 = {k: self.path.q[k] for k in self.path.keys}
            cup = self.cup_front(obs)                        # the door may have been opened with a bump: look again
            last = SP.open_part()[-1]
            self.log(f"cup in the microwave at {np.round(cup, 3).tolist()} (front frame), planned {s['cup_front']}")
            obs = yield from self.follow(obs, [SP.W(last, part='cup')] + SP.cup_part(cup, s["spot"]), s["open"]["cam"], q1)
            To = self.obj_T(obs)
            self.log(f"cup on the counter at {np.round(self.cup_front(obs), 3).tolist()} (front frame) z {To[2, 3]:.3f}, planned {s['spot']}")
            self.phase = "to_close"
            skip = os.environ.get("R1PRO_SERVE_SKIP") or ""      # negative controls: leave one step out (close | carry | tip)
            obs = yield from self.go(obs, rt["open>hub"])
            if skip == "close":
                self.log("negative control: the door stays open")
                obs = yield self.emit_joints(q_ready, speed=.7, min_s=1.0)
                yield from super().script(obs)
                return
            obs = yield self.jaw(0.0, .5)
            obs = yield self.emit_joints(dict(s["close"]["q0"]), speed=.7, min_s=1.0)
            obs = yield from self.go(obs, rt["hub>close"])
            obs = yield from self.follow(obs, SP.close_part(s["close"]["shut"]), s["close"]["cam"], s["close"]["q0"])
            self.phase = "to_cup"
            obs = yield self.emit_joints(q_ready, speed=.7, min_s=1.0)      # the hand comes in first: driving off with it out scrapes the door
            obs = yield from self.go(obs, rt["close>hub"])
            if skip == "carry":
                self.log("negative control: the cup stays on the counter")
                return
            if skip == "tip":
                yield from self.tip_over(super().script(obs))
                return
            yield from super().script(obs)

    return ServeOracle
