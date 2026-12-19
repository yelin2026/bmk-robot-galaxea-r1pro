"""Walk the reference solution of one layout without a simulator: perfect joint tracking, objects still until the closed
jaw is on them, then rigid in the hand. Seconds instead of ten minutes; finds IK failures, branch jumps and the hand
going through the table or an object.

    BMKGEN_SITE=... python robots/galaxea_r1pro/tools/oracle_dry.py <out>/manifest_r1pro.json [task] [--top-z 0.7474] [--rows out.json]

Reports per phase the smallest gap of the gripper / wrist spheres (r1pro_reach) to the support (its polygon, the plan's
table) and to every object that is not in the hand, and where each object ends.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "robots/galaxea_r1pro")]

import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("manifest")
ap.add_argument("task", nargs="?")
ap.add_argument("--urdf", default=None)
ap.add_argument("--rows", default=None)
a = ap.parse_args()
man = json.loads(Path(a.manifest).read_text())
e = next(x for x in man if a.task in (None, x["task"]))
plan = json.loads(Path(e["plan"]).read_text())
if plan.get("error"):
    sys.exit(f"plan error: {plan['error']}")
out = Path(a.manifest).parent
os.environ.setdefault("R1PRO_URDF", a.urdf or json.loads((out / "artifacts/s3_robot/robot_card.json").read_text())["urdf"])

from shapely.geometry import Point, Polygon  # noqa: E402
from bmk_robot_galaxea_r1pro import oracle_server as O, r1pro as R1, r1pro_reach as RR, r1pro_pour as PO  # noqa: E402

R1.set_ee(plan.get("end_effector"))
orc = O.Oracle(plan, None)
orc.log = lambda m, **k: None if m == "trace" else print("   [oracle]", m[:220])
sv = RR.Solver(os.environ["R1PRO_URDF"])
meta = {m_["asset_id"]: m_ for m_ in (json.loads(p.read_text()) for p in (out / "artifacts/s1b_physics").glob("*.meta.json"))}
objs, size = {}, {}
for o in e["objects"]:
    T = RR.planar_T(o["xyz"][0], o["xyz"][1], math.radians(o["yaw"]), o["xyz"][2])
    objs[o["name"]] = T
    m_ = meta[o["asset_id"]]
    size[o["name"]] = (list(m_["size_m"]), float(m_["bottom_offset_m"]))
surf = json.loads((out / "artifacts/s2_scene/scene_meta.json").read_text())["surfaces"]
x0 = next(iter(objs.values()))[:3, 3]
tab = next(s for s in surf if s.get("polygon") and Polygon(s["polygon"]).contains(Point(x0[:2])) and abs(s["top_z"] - x0[2]) < 0.2)
poly, top = Polygon(tab["polygon"]), float(tab["top_z"])
names = [*R1.BASE_JOINTS.values(), *R1.TORSO, *R1.ARM, *R1.LEFT_ARM, *R1.hand_module().OPEN]
q = {n: 0.0 for n in names}
q.update(R1.hand_module().OPEN)
start = e["robot"]
Tb = RR.planar_T(start[0], start[1], math.radians(start[2]))
quat = lambda T: (lambda s: [*map(float, T[:3, 3]), float(s[3]), float(s[0]), float(s[1]), float(s[2])])(
    __import__("scipy.spatial.transform", fromlist=["Rotation"]).Rotation.from_matrix(T[:3, :3]).as_quat())
held, T_ho, stats, t, allrows = None, None, {}, 0.0, []
qv = lambda: dict(sv.ch.dict(sv.q_rest), **{k: v for k, v in q.items() if k in R1.ARM + R1.TORSO})
tool = lambda: Tb @ sv.ch.fk(qv())


def gaps():
    g_tab, g_obj = 9.9, (9.9, "")
    for link, o, r in RR.GRIPPER_SPHERES + PO.ARM_SPHERES:
        c = (Tb @ sv.ch.link_pose(qv(), link) @ np.array([*o, 1.0]))[:3]
        d = poly.distance(Point(c[:2]))
        v = max(top - c[2], 0.0) if c[2] < top else 0.0
        g = (c[2] - top if d == 0 else math.hypot(d, max(c[2] - top, 0.0))) - r      # the slab, taken as solid below
        g_tab = min(g_tab, g)
        for n, T in objs.items():
            if n == held:
                continue
            (sx, sy, sz), bo = size[n]
            L = np.linalg.inv(T) @ np.array([*c, 1.0])
            dx = np.maximum(np.abs([L[0], L[1], L[2] + bo - sz / 2]) - np.array([sx, sy, sz]) / 2, 0.0)
            g = float(np.linalg.norm(dx)) - r
            if g < g_obj[0]:
                g_obj = (g, n)
    return g_tab, g_obj


for _ in range(400):
    ph0 = orc.phase
    obs = {"t": t, "joint_names": names, "q": [q[n] for n in names], "base_link_pose": quat(Tb), "base_pose": list(start),
           "ee_pose": {"right": quat(Tb @ sv.ch.link_pose(qv(), "right_arm_link7"))},
           "truth": {"objects": {n: quat(T) for n, T in objs.items()}}}
    act = orc.step(obs)
    if not act or orc.phase == "hold":
        break
    ph = orc.phase
    for row in act.get("q") or []:
        q.update(dict(zip(act["joint_names"], row)))
        t += 1 / 30.0
        f = q["right_gripper_finger_joint1"]
        if held is None and f < 0.03:
            c = tool()[:3, 3]
            for n, T in objs.items():
                (sx, sy, sz), bo = size[n]
                L = (np.linalg.inv(T) @ np.array([*c, 1.0]))[:3]
                if abs(L[0]) < sx / 2 + 0.01 and abs(L[1]) < sy / 2 + 0.01 and -bo - 0.01 < L[2] < sz - bo + 0.03:
                    held, T_ho = n, np.linalg.inv(tool()) @ T
                    break
        elif held is not None and f > 0.045:
            held = None
        if held is not None:
            objs[held] = tool() @ T_ho
        gt, go = gaps()
        s = stats.setdefault(ph, {"t0": round(t, 2), "table": [9.9, 0], "obj": [9.9, "", 0], "held": set()})
        if gt < s["table"][0]:
            s["table"] = [round(float(gt), 3), round(t, 2)]
        if go[0] < s["obj"][0]:
            s["obj"] = [round(go[0], 3), go[1], round(t, 2)]
        s["held"].add(held)
        s["t1"] = round(t, 2)
        allrows.append([round(t, 3), {k: round(q[k], 4) for k in R1.TORSO + R1.ARM}, held])
    if act.get("base"):
        t += len(act["base"]) / 30.0
print(f"table {tab['name']} top {top:.4f}")
for k, s in stats.items():
    print(f"{k:12s} {s['t0']:6.2f}-{s['t1']:6.2f}  gap table {s['table']}  object {s['obj']}  held {sorted(map(str, s['held']))}")
for n, T in objs.items():
    o = next(x for x in e["objects"] if x["name"] == n)
    print(f"{n}: moved {np.round(T[:3, 3] - np.array(o['xyz']), 3).tolist()}, {math.degrees(math.acos(max(-1, min(1, T[2, 2])))):.1f} deg off upright")
if a.rows:
    Path(a.rows).write_text(json.dumps(allrows))
