"""plugin loads in create_bmk and its pure-python hooks work (no Isaac, no assets): run from the create_bmk checkout
    .venv/bin/python -m pytest -q robots/galaxea_r1pro/tests"""
import numpy as np

from bmkgen import robot_api, robot_presets


def test_plugin_is_found_and_owns_r1pro():
    p = robot_api.get("galaxea_r1pro")
    assert "r1pro" in p.presets and p.kinds == ("r1pro",)
    r = robot_presets.expand({"preset": "r1pro"})
    assert r["kind"] == "r1pro" and r["sim"] == "r1pro_isaac" and "{assets_root}" in r["usd"]
    assert robot_api.plugin_for(r) is p and robot_api.stage_plugin(r) is p
    assert robot_presets.builds_here(r, "s6_build") and not robot_presets.builds_here(r, "s7_physics")
    assert robot_api.plugin_for({"plugin": "galaxea_r1pro", "preset": "r1pro"}) is p
    assert robot_api.stance_geom("r1pro")["EDGE_MAX_M"] == 0.46


def test_tool_frame_and_hand_limits():
    from bmk_robot_galaxea_r1pro import r1pro as R1, r1pro_hand as H
    T = R1.tool_offset()
    assert T.shape == (4, 4) and np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-6)
    lim = R1.hand_limits()
    assert set(lim) >= {"power", "pinch"} and 0.03 < R1.max_width() < 0.15
    assert H.choose(0.05) in ("power", "pinch")


def test_digest_is_stable():
    p = robot_api.get("galaxea_r1pro")
    assert p.digest() == p.digest() and len(p.digest()) == 16
    assert any(f.name == "oracle_server.py" for f in p.code_files())
