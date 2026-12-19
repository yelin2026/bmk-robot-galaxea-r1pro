# Galaxea R1 Pro + Wuji Hand 2.2 in bmkgen (robot.preset r1pro) — interface contract (12-07)

create_bmk robot plugin `galaxea_r1pro` (this repo, a submodule at create_bmk `robots/galaxea_r1pro`). Same
architecture as the G1 (robot.preset g1): create_bmk builds task USDs + a manifest (s6, this plugin's s6_build hook),
the episodes run in plain Isaac Sim through the evaluate_sim_bmk runner `tools/r1pro/run_episode.py` (judged by
BmkJudgeHook), reference solution `bmk_robot_galaxea_r1pro/oracle_server.py`, acceptance `tools/r1_accept.py`
(s7–s9 equivalent, from create_bmk tools/g1_accept.py).

End effector (12-08): the R1 Pro's own right parallel gripper by default (`r1pro_gripper.py`, robot USD
`r1pro_gripper.usda`, runner `--hand-cfg configs/r1pro_gripper.json`: fingers right_gripper_finger_joint1/2, 0 closed ..
0.05 m open, hook open end upper), or the Wuji Hand 2.2 with `robot.hand: wuji` (`r1pro_hand.py`, `r1pro_wuji.usda`,
`configs/r1pro_hand.json`). Plans and manifest entries carry `end_effector` and `hand_cfg`; the oracle picks the hand
module from the plan (plans without the field: Wuji).

## Files
| part | files |
|---|---|
| robot model | assets `robot/galaxea_r1pro/{r1pro,wuji_hand2_2}` (downloaded, README), combined USD `robot/galaxea_r1pro/r1pro_wuji.usda` (built by `tools/build_r1pro_wuji.py`) |
| create_bmk side (preset, s3/s5/s6 hooks) | `bmk_robot_galaxea_r1pro/plugin.py` (preset `r1pro`, hooks), `r1pro.py`, `r1pro_task.py`, `r1pro_reach.py`; project templates `projects/*.yaml` |
| hand / grasp | `bmk_robot_galaxea_r1pro/r1pro_hand.py` (grasp types, hand joint targets, TCP per grasp type, width limits), `tools/hand_subtests.py`, `tools/hand_load_test.py` |
| runner + adapter (evaluate_sim_bmk) | `bmk/adapters/isaac_r1pro.py`, `tools/r1pro/run_episode.py` (in evaluate_sim_bmk) |
| oracle + accept | `bmk_robot_galaxea_r1pro/oracle_server.py`, `tools/r1pro_episode.sh`, `tools/r1_accept.py`, export `bmk_robot_galaxea_r1pro/r1pro_export.py` |

## Robot in the task USD
- `/World/Robot` = reference to the combined USD, Xform at the layout start (x, y, yaw); base on the virtual joints
  `base_footprint_{x,y,rz}_joint` (relative to that start), z / rx / ry locked; articulation root on a world fixed joint;
  robot links without gravity, wheels without collision (xrobot findings: TCP tracking 0.3 cm).
- Right arm only (`right_arm_joint1..7`), torso `torso_joint1..4`, left arm parked (`other_arm`), Wuji right hand
  20 dofs (`r_*`) merged into the articulation.

## Manifest `manifest_r1pro.json` (per layout, like manifest_g1.json)
task, task_id, layout, template, spec, card_id, platform `r1pro_wuji`, bindings, robot [x, y, yaw_deg], arm `right`,
route, stances, scene_usd (relative to the assets root), instruction(_zh), t_max_steps, control_hz (30),
physics_hz (120), objects, plan (path of `<layout>_plan_r1pro.json`), contract, files.

## Plan `<layout>_plan_r1pro.json` (s6, read by the oracle)
Like g1_task.plan: task_id, layout, template, arm, start, kind (`nav` | pick/place), sites
[{key grasp|place|goal, stance [x, y, yaw_deg], xyz (place), mode place|drop}], obj, obj_prim, asset_id, size_m,
bottom_offset_m, com, grasps (object frame: kind, pos, approach, closing, width_m, score, filtered to the Wuji
limits of r1pro_hand), grasp_mode, `torso_hint` (optional) instead of the G1 pelvis_z.

## Policy protocol `r1pro-bmk/0.1` (websocket msgpack, one request per control step decision, like the G1 runner)
obs: t, step, task, instruction(_en), joint_names, q, dq, base_pose [x, y, yaw_deg] (world),
ee_pose {right: [x,y,z,qw,qx,qy,qz] TCP world}, hand {right: 0..1}, truth (with --truth: objects, hand) , images (with --cams).
action: optional rows of
- `q`: {"joint_names": [...], "q": [[...]]} absolute targets (torso / arms / hand joints),
- `base`: rows [x, y, yaw_deg] world targets (runner rate-limits to 0.6 m/s, 90 deg/s),
- `hand`: rows of closure 0 (open) .. 1 (closed) with optional `grasp_type` (`pinch` | `power`, default from r1pro_hand),
- `done`: true.
Hook gripper state: joint `r_index_finger_mcp_flex`, BMK_GRIP_OPEN lower, BMK_GRIP_DELTA from r1pro_hand.

## Gripper reference solution next to shelves and in carts (12-16, real arm effort 55 / 25 / 18 N m)
With the old 3x arm effort the arm pushed through what it touched; with the real one it stalls. What the planner has to get right:
- world: `curobo_env.largest_faces` keeps the largest triangles of big meshes. Dropping every k-th face left 38 % of the
  store shelf and 10 % of the cashier counter, plans went through the holes.
- wrist camera: its own collision link `wrist_camera`, stays on when the hand spheres are off. Side grasps are tried with
  the camera below and above (roll 0 / 180): below, it reaches deeper than half an 11.5 cm can.
- held box: spheres near its faces and corners (`object_spheres`), 4 mm corner gap instead of 16.
- cart: grasp -> pre-grasp -> via worked out backwards from a clear grasp posture as checked lines (`line_q`); hand tilted
  +-20 / 35 deg when no upright grasp is clear; fingers close to 4 mm inside the box faces (`box_close_q`).
- carry: straight up as a checked line when cuRobo finds no path, lower for a tilted hand (bottom 5 cm over the basket rim).
- drive: the carry posture is swept along the route (`drive_hits`), another hand position is taken when it touches
  something; a hand turned for the drive is turned back for the place.
- shelf: `place_alternatives`: entry pose in front of the shelf, line in, line down (6 / 3.5 cm), out the same way.
- `PlannerClient` starts the planner again after a request over its timeout.
Checks: `tools/curobo_offline.py` (no sim), the `drive_hits` / `line_q` lines of oracle.log (link and depth).

## Liquid (`pour`, 12-16)
`r1pro_pour.py`: the gripper holds a round filled container around its body, pours it, stands it back. Plan `kind: pour`
with `pour` (bmkgen.primitives.pour_step, body grasp, + `src_c`, `lip_r`, `mouth_local`, `receiver`) and `pour_hint`
{yaw, flip, dir}: the option s5 walked, tried first by the oracle. s5 and the oracle run the same search.
Physics (evaluate_sim_bmk runner, 12-19): the robot and every object run on CPU PhysX with CCD on, the liquid alone on
GPU PhysX in a physics scene of its own, 240 Hz, when the task USD has a PhysxParticleSystem (particles at
`/World/Fluid/liquid/entity/Particles`); the runner refuses to start with other physics. Measured 12-19: on CPU, CCD on
or off gives frame-identical results (penetration about 0.2 mm); with the robot and objects on GPU PhysX the fingers sink
1–4 cm into the microwave door, so do not move them to the GPU.
