# Notices and licenses

| Part | License |
|---|---|
| The robot plugin in this repository (`bmk_robot_galaxea_r1pro/`, `tools/`, `projects/`, `docs/`, `tests/`, `examples/`) | MaxInsights code. Use is governed by the agreement under which this package was delivered. |
| `bmk_robot_galaxea_r1pro/data/r1pro.json`, `r1pro_curobo_spheres.json` | Our robot configuration and collision spheres, derived from the Galaxea R1 Pro model of BEHAVIOR-1K OmniGibson (MIT); same terms as the code. |
| Galaxea R1 Pro model (USD / URDF), not bundled | `tools/download_assets.sh` fetches it from the Hugging Face dataset `behavior-1k/omnigibson-robot-assets` (`models/r1pro`), MIT License. The ready-built `robot/galaxea_r1pro/` in the HotelBench benchmark's `assets/` comes from it. |
| Wuji Hand 2.2 model, not bundled | `wuji-technology/wuji-description`, MIT License (optional end effector). Drive gains in `tools/build_r1pro_wuji.py` are taken from `wuji-technology/wuji-sim`, Apache License 2.0. |
| cuRobo (optional, not bundled) | Used by `curobo_*.py` only when a cuRobo venv is present; under NVIDIA's own cuRobo license. |
| NVIDIA Isaac Sim (the runtime image) | Not bundled; NVIDIA Omniverse License Agreement (see the evaluation package's `NOTICE.md`). |
