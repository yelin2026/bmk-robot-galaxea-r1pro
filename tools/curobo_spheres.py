"""cuRobo collision spheres of the R1 Pro links -> bmk_robot_galaxea_r1pro/data/r1pro_curobo_spheres.json (read by bmk_robot_galaxea_r1pro/curobo_env.py),
taken from OmniGibson's R1 Pro cuRobo description (robot/galaxea_r1pro/r1pro/curobo/r1pro_description_curobo_arm.yaml,
same link frames as r1pro_original_mirror.urdf: the joint origins agree). The Galaxea gripper links are not collision
links of the cuRobo robot: with the Wuji hand curobo_env.WUJI_SPHERES go on right_arm_link7; with the R1 Pro's own
gripper (the default end effector) the gripper's spheres of the same description, moved into the right_arm_link7 frame
with the fingers OPEN (the widest envelope; prismatic finger joints at their upper limit, URDF joint origins), are
stored under "_gripper_link7" ([x, y, z, r] in link7) and go on right_arm_link7 the same way.
  python3 tools/curobo_spheres.py <assets>/robot/galaxea_r1pro/r1pro/curobo/r1pro_description_curobo_arm.yaml \
      --urdf <assets>/robot/galaxea_r1pro/r1pro/urdf/r1pro_original_mirror.urdf
"""
import argparse
import json
import os
import sys

import xml.etree.ElementTree as ET

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))    # this plugin repo
sys.path.insert(0, ROOT)


GRIPPER_LINKS = ("right_gripper_link", "right_gripper_finger_link1", "right_gripper_finger_link2", "right_realsense_link")


def _T(xyz, rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    T = np.eye(4)
    T[:3, :3] = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                          [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                          [-sp, cp * sr, cp * cr]])
    T[:3, 3] = xyz
    return T


def link7_frames(urdf: str, base: str = "right_arm_link7"):
    """{link: 4x4 in the base link frame} of the links below base (fixed / prismatic joints; prismatic at the upper
    limit = fingers open)"""
    joints = {}
    for j in ET.parse(urdf).getroot().findall("joint"):
        o = j.find("origin")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        ax = j.find("axis")
        lim = j.find("limit")
        joints[j.find("child").get("link")] = (j.find("parent").get("link"), j.get("type"), _T(xyz, rpy),
                                                np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else None,
                                                float(lim.get("upper", 0)) if lim is not None else 0.0)
    out = {}
    for l in joints:
        T, cur, ok = np.eye(4), l, False
        while cur in joints:
            par, ty, To, ax, up = joints[cur]
            Tq = np.eye(4)
            if ty == "prismatic":
                Tq[:3, 3] = ax * up
            T = To @ Tq @ T
            cur = par
            if cur == base:
                ok = True
                break
        if ok:
            out[l] = T
    return out


def gripper_link7(sp: dict, urdf: str) -> list:
    """the gripper's spheres [x, y, z, r] in right_arm_link7 (fingers open)"""
    fr = link7_frames(urdf)
    out = []
    for l in GRIPPER_LINKS:
        for s in sp.get(l, []):
            if float(s["radius"]) <= 0 or l not in fr:
                continue
            p = fr[l] @ np.array([*map(float, s["center"]), 1.0])
            out.append([round(float(v), 5) for v in p[:3]] + [float(s["radius"])])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("yaml")
    ap.add_argument("--out", default=os.path.join(ROOT, "bmk_robot_galaxea_r1pro/data/r1pro_curobo_spheres.json"))
    ap.add_argument("--urdf", default="", help="r1pro_original_mirror.urdf: also export the gripper spheres (_gripper_link7)")
    a = ap.parse_args()
    from bmk_robot_galaxea_r1pro.curobo_env import R1_COLLISION_LINKS
    k = yaml.safe_load(open(a.yaml))["robot_cfg"]["kinematics"]
    sp = k["collision_spheres"]
    out = {l: [[float(v) for v in s["center"]] + [float(s["radius"])] for s in sp[l] if float(s["radius"]) > 0]
           for l in R1_COLLISION_LINKS if l in sp}
    ig = {l: [x for x in v if x in R1_COLLISION_LINKS] for l, v in (k.get("self_collision_ignore") or {}).items()
          if l in R1_COLLISION_LINKS}
    extra = {}
    if a.urdf:
        extra["_gripper_link7"] = gripper_link7(sp, a.urdf)
    json.dump({"source": os.path.basename(a.yaml), "_ignore": ig, **out, **extra}, open(a.out, "w"), indent=0)
    print({l: len(v) for l, v in {**out, **extra}.items()}, "->", a.out)


if __name__ == "__main__":
    main()
