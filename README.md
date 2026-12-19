# bmk-robot-galaxea-r1pro

Robot plugin `galaxea_r1pro` for **create_bmk** (= the BMK generator `generative-sim-bmk`, Python package `bmkgen`): the **Galaxea R1 Pro**
(holonomic base, 4-joint torso, 7-dof arms) with, on the right arm, **its own parallel gripper (default)** or a
**Wuji Hand 2.2** (`robot.hand: wuji`). create_bmk generates tasks,
layouts and task USDs for this robot; the episodes run in plain Isaac Sim through the evaluate_sim_bmk R1 Pro runner,
with this repo's reference-solution server as the policy.

This repo holds code and small data only. **No robot USD / URDF / mesh is included.** For HotelBench-R1Pro you need
none: the built robot model ships in the benchmark's `assets/robot/galaxea_r1pro/` (the model the reference solutions
were accepted with), so use it as delivered. Downloading and building (section 2) is only for a new setup without it;
the scripts refuse to replace an existing model unless forced.

```
bmk_robot_galaxea_r1pro/     the plugin package (create_bmk imports it as bmk_robot_galaxea_r1pro)
  plugin.py                  hooks: preset r1pro, s1b rig, s3 card, s5 stance geometry + plan check, s6 build, export
  r1pro.py                   robot facts: joints, TCP, footprint, init pose, controller, s3 profile
  r1pro_gripper.py           the R1 Pro gripper: grasp type, finger targets, TCP, width limits, grasp rule (default)
  r1pro_hand.py              Wuji grasp types (power / pinch), hand joint targets, TCP per type, width limits
  r1pro_reach.py             arm + torso IK with body / ceiling clearance (s5 plan check, oracle)
  r1pro_task.py              s6: task USD per layout, manifest_r1pro.json, reference-solution plans, contract
  oracle_server.py           reference-solution policy server (websocket, protocol r1pro-bmk/0.1)
  oracle_regrasp.py          failure checks + re-grasp after a failed grasp / drop (outer layer of the oracle)
  r1pro_export.py            evaluation package of an accepted BMK
  curobo_env.py, curobo_planner.py   cuRobo world (task USD) + R1 Pro/Wuji robot, MotionGen process for the oracle
  curobo_s5_env.py, s5_curobo.py     s5 pre-plan filter (layout.curobo_prefilter) in the cuRobo venv
  data/r1pro_curobo_spheres.json     collision spheres of the R1 Pro links (tools/curobo_spheres.py)
  data/r1pro.json            robot config (joints, torso search, collision spheres, Wuji mount / TCP)
tools/
  download_assets.sh         fetch R1 Pro + Wuji models into <assets_root>/robot/galaxea_r1pro/
  build_r1pro_wuji.py        build robot/galaxea_r1pro/r1pro_wuji.usda, or with --ee gripper r1pro_gripper.usda
  hand_load_test.py          Isaac load check of the combined USD
  hand_subtests.py           Wuji grasp sub-tests (hold / carry / slip per object, grasp type)
  r1pro_episode.sh           one episode on a sim host (oracle server + evaluate_sim_bmk runner), used by r1_accept.py
  replay_reference.sh        replay one layout's reference solution in the evaluation container (installed package)
  replay_hotelbench.sh       replay every layout of the HotelBench-R1Pro tasks (or of given manifests), summary table
  curobo_offline.py, curobo_spheres.py   cuRobo sub-test of the oracle on a manifest / sphere export
  r1_accept.py               acceptance (s7-s9 equivalent): reference solution + null policies on the sim hosts
projects/                    project templates (our store sandbox BMKs: GRS-1/2/3, PLC-1/2/3, NAV, NAV-avoid)
docs/R1PRO.md                interface contract: task USD, manifest, plan, policy protocol, judge hook
examples/site.example.yaml   EXAMPLE site config (hosts / paths are placeholders)
tests/test_galaxea_r1pro_plugin.py         plugin loads, preset / hooks / TCP sanity (no Isaac)
```

## 1. Install into create_bmk

create_bmk (generative-sim-bmk) loads plugins from `robots/<dir>/bmk_robot_*/` or from `BMKGEN_ROBOT_PLUGINS`.
From the source packages:

```bash
tar -xzf generative_sim_bmk_src_<date>.tar.gz                    # -> generative-sim-bmk/
mkdir -p generative-sim-bmk/robots/galaxea_r1pro
tar -xzf bmk_robot_galaxea_r1pro_src_<date>.tar.gz -C generative-sim-bmk/robots/galaxea_r1pro --strip-components=1
# or, a copy elsewhere:  export BMKGEN_ROBOT_PLUGINS=/path/to/bmk-robot-galaxea-r1pro
cd generative-sim-bmk && python3 -m pytest -q -p no:cacheprovider robots/galaxea_r1pro/tests
```

### Replay the reference solutions of an installed package (e.g. HotelBench-R1Pro)

Inside the evaluation container of evaluate_sim_bmk (`tools/docker/bmk_docker.sh`), with this repo mounted:

```bash
CODE=<evaluate_sim_bmk checkout> bash robots/galaxea_r1pro/tools/replay_hotelbench.sh <out_root>
CODE=... bash robots/galaxea_r1pro/tools/replay_reference.sh <manifest.json> <task> <out_dir> [port] [gpu]
```

Each run writes `<out_dir>/result.json` (`success`, `sim_s`, `end_reason`), `sim.log`, `oracle.log` and the video.
The reference solution uses IK + interpolation by default (`ORACLE_CUROBO=0`); the evaluation image has no cuRobo.

## 2. Robot assets: download and build (new setups only; not for HotelBench)

| model | source | license | goes to |
|---|---|---|---|
| Galaxea R1 Pro (USD, URDF `r1pro_original_mirror.urdf`) | Hugging Face dataset `behavior-1k/omnigibson-robot-assets`, `models/r1pro` | MIT | `<assets_root>/robot/galaxea_r1pro/r1pro/` |
| Wuji Hand 2.2 (right hand USD / URDF) | github `wuji-technology/wuji-description`, release v2026.12.7 | MIT | `<assets_root>/robot/galaxea_r1pro/wuji_hand2_2/` |
| hand drive gains (values copied into the build script) | `wuji-technology/wuji-sim` Isaac Lab profile | Apache-2.0 | — |

```bash
tools/download_assets.sh <assets_root>                                     # both models
python tools/build_r1pro_wuji.py --root <assets_root>/robot/galaxea_r1pro --ee gripper   # -> r1pro_gripper.usda (default robot)
python tools/build_r1pro_wuji.py --root <assets_root>/robot/galaxea_r1pro              # -> r1pro_wuji.usda (robot.hand: wuji)
<isaac python> tools/hand_load_test.py --usd <assets_root>/robot/galaxea_r1pro/r1pro_wuji.usda   # optional load check
```

`<assets_root>` is create_bmk's `paths.assets_root` (site config; in the Isaac container it is `/geniesim_assets`).
The preset expects exactly these files:

- `{assets_root}/robot/galaxea_r1pro/r1pro_gripper.usda` (simulation, gripper: built above) or `r1pro_wuji.usda` (Wuji)
- `{assets_root}/robot/galaxea_r1pro/r1pro/urdf/r1pro_original_mirror.urdf` (kinematics: s3 / s5 / oracle IK)

The build bakes in: Wuji hand on `right_arm_link7` as one articulation (46 dofs), the articulation root on a world
fixed joint with the base on virtual x / y / yaw joints, OmniGibson torso / arm gains, wuji-sim hand gains, friction,
no gravity on robot links, TCP Xforms `right_tcp` (power) and `right_tcp_pinch`. Details in the script header.

Episodes also need the evaluate_sim_bmk R1 Pro runner: `tools/r1pro/run_episode.py` + `bmk/adapters/isaac_r1pro.py`
(both included in the delivered evaluate_sim_bmk).

## 3. Use it in your BMK scene

A project file selects the robot with its preset (or names the plugin explicitly):

```yaml
name: my_scene_pick_r1pro
out: "{assets_root}/bmkgen_out/my_bmks/my_scene_pick_r1pro"
scene:
  usd: "{assets_root}/background/my_scene/background.usda"
assets:
  - {id: cola, path: "{assets_root}/objects/.../cola.usda"}
robot: {preset: r1pro}                  # the R1 Pro gripper; {preset: r1pro, hand: wuji} for the Wuji Hand 2.2
                                        # (= {plugin: galaxea_r1pro, preset: r1pro}; keys next to it override the preset)
tasks:
  templates: []
  capability:                           # templates the R1 Pro reference solution runs: pick_place, place_on,
    - {id: grs1, template: place_on,    # place_slot, shelf_to_cart, cart_to_surface, nav_point / nav_goto / nav_avoid
       src: <surface from your s2 scene_meta>, dst: <surface>, bind: {obj: cola},
       zh: ["..."], en: ["Pick up the cola and put it on the counter."]}
layout: {per_task: 10, min_layouts: 5, n_try: 3000}
physics: {workers: 1}
```

Start from a template in `projects/` (our store sandbox scene; `galax_*.yaml` use the Wuji hand,
`galax_grs1_gripper.yaml` the gripper; swap scene, assets and surface names). Then:

```bash
.venv/bin/python -m bmkgen.cli run projects/my_scene_pick_r1pro.yaml --until s6_build   # tasks, layouts, task USDs, plans
.venv/bin/python robots/galaxea_r1pro/tools/r1_accept.py run projects/my_scene_pick_r1pro.yaml --slots simhost-a:0,1
PYTHONPATH=robots/galaxea_r1pro .venv/bin/python -m bmk_robot_galaxea_r1pro.r1pro_export projects/my_scene_pick_r1pro.yaml --task grs1
```

What each stage does for the R1 Pro (plugin hooks, see create_bmk `bmkgen/robot_api.py`):

| stage | R1 Pro behaviour |
|---|---|
| s1b | object-only physics tests (no Wuji grasp rig in create_bmk's physics_tests yet: `tools/hand_subtests.py`) |
| s3 | robot card from `r1pro.profile` (torso + right arm chain, Wuji TCP), holonomic base, footprint front/back/wide |
| s5 | store samplers without an IRM with the R1 Pro stance geometry; plan check = arm + torso IK (`r1pro_reach.check`) |
| s5 (optional) | `layout.curobo_prefilter: pre` pre-plans each layout before acceptance with cuRobo (`s5_curobo.py`, needs a cuRobo venv: `CUROBO_PYTHON` / site `paths.curobo_python`) |
| s6 | `r1pro_tasks/` task USDs, `manifest_r1pro.json`, `<layout>_plan_r1pro.json` (no genie_sim stages s7-s11) |
| accept | `tools/r1_accept.py`: reference solution (`oracle_server.py`, whole cuRobo joint trajectories per arm segment when a cuRobo venv is found; `ORACLE_CUROBO=0` = per-point IK) + stand_still / declare_done / flail per layout |

### Running episodes on your hosts

`tools/r1_accept.py` runs on the machine with the create_bmk checkout and starts episodes over ssh on sim hosts that
share a filesystem with it. Set (examples in `examples/site.example.yaml`): `SIM` (sim root on the hosts),
`MAP_FROM` / `MAP_TO` (assets root here / there), `EVAL_CODE` (evaluate_sim_bmk on the hosts), `BMKGEN_CODE`
(create_bmk copy on the hosts **with `robots/galaxea_r1pro` inside**), `R1_CLI_HOST`. One episode by hand:

```bash
SIM=... EVAL_CODE=... BMKGEN_CODE=... MAP_FROM=... tools/r1pro_episode.sh <out>/manifest_r1pro.json <task> <run_dir> 24100 oracle 0
```

## Notes

- Right arm by default, left arm parked; the pour, tool-sweep and two-hand plans also drive the left arm (r1pro_left.py). Base on virtual joints (no wheel physics): TCP tracking 0.3 cm in Isaac.
- The Wuji hand is driven per grasp type (power / pinch) with whole-hand joint targets; the judge hook reads
  `r_index_finger_mcp_flex` as the gripper state (docs/R1PRO.md).
- Keep `layout.per_task` above `min_layouts`: not every layout passes the reference solution (our GRS-3 needed 22).
