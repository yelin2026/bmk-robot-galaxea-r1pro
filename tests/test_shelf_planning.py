"""held-object spheres, wrist camera link and planner restart (12-16: shelf tasks under the real arm force)"""
import itertools
import os
import stat
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bmk_robot_galaxea_r1pro.curobo_env import ATTACH_N, largest_faces, object_spheres  # noqa: E402
from bmk_robot_galaxea_r1pro.curobo_planner import PlannerClient  # noqa: E402


def _gap(size, pts):
    sp = np.array([s for s in object_spheres(size, np.eye(4)) if s[3] > 0])
    return (np.linalg.norm(np.asarray(pts)[:, None] - sp[None, :, :3], axis=2) - sp[None, :, 3]).min(1).max()


def test_box_corners_are_covered():
    for size in ([0.0493, 0.073, 0.0973], [0.05, 0.12, 0.2], [0.03, 0.05, 0.05]):
        assert len(object_spheres(size, np.eye(4))) == ATTACH_N
        corners = [np.array(c) * np.array(size) / 2 for c in itertools.product((-1, 1), repeat=3)]
        assert _gap(size, corners) < 0.006, size


def test_round_object_spheres_stay_inside():
    size = [0.0647, 0.0647, 0.115]
    for x, y, _, r in [s for s in object_spheres(size, np.eye(4)) if s[3] > 0]:
        assert np.hypot(x, y) + r < 0.0647 / 2 + 0.003


def test_large_mesh_keeps_its_surface():
    """a board of 2 large triangles next to 998 crumbs: the board stays"""
    pts = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    faces = []
    for i in range(998):
        faces.append([len(pts), len(pts) + 1, len(pts) + 2])
        pts += [[i, 0, 1], [i + 0.001, 0, 1], [i, 0.001, 1]]
    faces[501:501] = [[0, 1, 2], [0, 2, 3]]
    kept = largest_faces(np.array(pts, float), np.array(faces), 100)
    assert len(kept) == 100 and [0, 1, 2] in kept.tolist() and [0, 2, 3] in kept.tolist()


STUB = """#!/usr/bin/env python3
import json, os, sys, time
for l in sys.stdin:
    r = json.loads(l)
    if r["cmd"] == "quit":
        break
    if r["cmd"] == "slow":
        time.sleep(30)
    print(json.dumps({"ok": True, "pid": os.getpid(), "attach": r.get("attach")}), flush=True)
"""


def test_planner_restarts_after_a_timeout(tmp_path):
    py = tmp_path / "py"
    py.write_text(STUB)
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    c = PlannerClient(str(py), "u", "s")
    assert c.wait_ready(20)
    a = c.request({"cmd": "plan", "attach": [[0, 0, 0, 0.01]]})
    assert not c.request({"cmd": "slow"}, timeout=1)["ok"]
    b = c.request({"cmd": "plan", "attach": "keep"})
    assert b["ok"] and b["pid"] != a["pid"] and b["attach"] == [[0, 0, 0, 0.01]]
    c.close()
