"""plugin loads in create_bmk and its pure-python hooks work (no Isaac, no assets): run from the create_bmk checkout
    .venv/bin/python -m pytest -q robots/galaxea_r1pro/tests"""
import numpy as np
import pytest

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


def test_end_effectors():
    from bmk_robot_galaxea_r1pro import r1pro as R1, r1pro_gripper as G, r1pro_hand as H
    try:
        g = robot_presets.expand({"preset": "r1pro"})                    # no robot.hand: the R1 Pro gripper
        w = robot_presets.expand({"preset": "r1pro", "hand": "wuji"})
        assert g["end_effector"] == "gripper" and g["usd"].endswith("r1pro_gripper.usda") and g["platform"] == "r1pro_gripper"
        assert w["end_effector"] == "wuji_hand" and w["usd"].endswith("r1pro_wuji.usda") and w["id"] == "r1pro_wuji"
        with pytest.raises(ValueError):
            robot_presets.expand({"preset": "r1pro", "hand": "sharpa"})
        for ee, mod, types in (("gripper", G, {"power"}), ("wuji_hand", H, {"power", "pinch"})):
            R1.set_ee(ee)
            T = R1.tool_offset()
            assert T.shape == (4, 4) and np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-6)
            assert R1.hand_module() is mod and set(R1.hand_limits()) == types and 0.03 < R1.max_width() < 0.15
            assert R1.control()["hand"]["runner_cfg"].endswith("r1pro_gripper.json" if ee == "gripper" else "r1pro_hand.json")
        R1.set_ee("gripper")
        T = R1.tool_offset()
        assert np.allclose(T[:3, 2], [0, 0, -1]) and np.allclose(T[:3, 3], G.TYPES["power"]["tcp_xyz"])   # approach -z
        r = G.grasp_rule([0.065, 0.065, 0.12])                              # a can: side, across 6.5 cm, fits
        assert r["mode"] == "side" and r["fits"] and r["type"] == "power"
        assert not G.grasp_rule([0.12, 0.12, 0.05])["fits"]                  # wider than the jaw
        assert H.choose(0.05) in ("power", "pinch")
    finally:
        R1.set_ee("gripper")


def test_digest_is_stable():
    p = robot_api.get("galaxea_r1pro")
    assert p.digest() == p.digest() and len(p.digest()) == 16
    assert any(f.name == "oracle_server.py" for f in p.code_files())
