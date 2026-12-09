"""create_bmk robot plugin: Galaxea R1 Pro + Wuji Hand 2.2 (right arm). See README.md / docs/R1PRO.md.
create_bmk finds it under robots/<this repo>/ (git submodule) or through BMKGEN_ROBOT_PLUGINS (bmkgen/robot_api.py)."""
try:
    from .plugin import PLUGIN  # noqa: F401
except ModuleNotFoundError as e:   # standalone use without create_bmk on the path (the cuRobo worker, sim-host tools)
    if not (e.name or "").startswith("bmkgen"):
        raise
