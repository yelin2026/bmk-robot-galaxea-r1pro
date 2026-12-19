#!/usr/bin/env bash
# One R1 Pro + Wuji episode of a generated task (create_bmk robot.preset r1pro, plugin galaxea_r1pro) on a sim host, host mode:
#   r1pro_episode.sh <manifest_r1pro.json> <task> <out_dir> <port> [policy] [gpu]
# Starts bmk_robot_galaxea_r1pro/oracle_server.py (policy oracle | stand_still | declare_done | flail) on <port>, then
# evaluate_sim_bmk tools/r1pro/run_episode.py --scene <task USD> --truth --policy localhost:<port>, judged online with
# the manifest's card / bindings / contract. MAP_FROM / MAP_TO rewrite the manifest's host paths (tools/g1_episode.sh).
# env: SIM, EVAL_CODE, BMKGEN_CODE, MAP_FROM, MAP_TO, MAX_S (default: manifest t_max), VIDEO (default 1)
# VIDEO=1 records the third-person view and the robot's head camera (VIDEO_SIZE, default 1280x960; VIDEO_FPS, default 15)
# and joins them side by side, unscaled, into <out_dir>/episode.mp4 (12-16, asked by the user)
set -uo pipefail
MAN=$1; TASK=$2; W=$3; PORT=$4; POLICY=${5:-oracle}; GPU=${6:-0}
SIM=${SIM:?sim root on this host (bin/geniesim-host-env.sh)}
PLUGIN_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)        # this plugin repo
EVAL_CODE=${EVAL_CODE:?}; BMKGEN_CODE=${BMKGEN_CODE:?}
MAP_FROM=${MAP_FROM:?assets root of the manifest paths}; MAP_TO=${MAP_TO:-$SIM/genie_sim_assets}
mkdir -p "$W"
read -r SCENE SPEC CONTRACT PLAN TMAX STANCE < <(/usr/bin/python3.12 "$BMKGEN_CODE/tools/g1_episode_args.py" "$MAN" "$TASK" "$W/bindings.json" "$MAP_FROM" "$MAP_TO")
[ -n "${STANCE:-}" ] || { echo "manifest lookup failed for $TASK" > "$W/preflight_failed"; exit 3; }
MAX_S=${MAX_S:-$TMAX}
# end effector config of the runner (manifest hand_cfg: configs/r1pro_gripper.json | configs/r1pro_hand.json; older
# manifests: Wuji)
HAND_CFG=$(/usr/bin/python3.12 -c 'import json,sys; m=json.load(open(sys.argv[1])); e=[x for x in m if x["task"]==sys.argv[2]]; print((e[0] if e else {}).get("hand_cfg") or "configs/r1pro_hand.json")' "$MAN" "$TASK")
# fixed video cameras of the task (manifest video_cams), else the follow camera
VCAMS=$(/usr/bin/python3.12 -c 'import json,sys; m=json.load(open(sys.argv[1])); e=[x for x in m if x["task"]==sys.argv[2]]; v=(e[0] if e else {}).get("video_cams"); print(json.dumps(v) if v else "")' "$MAN" "$TASK")
printf '{"task": "%s", "policy": "%s", "scene": "%s", "max_s": %s, "gpu": "%s", "port": %s}\n' \
  "$TASK" "$POLICY" "$SCENE" "$MAX_S" "$GPU" "$PORT" > "$W/episode.json"
date +%s > "$W/start_epoch"
# the episode before on this port may still be shutting down (12-16: two acceptance runs lost to "address already in use")
for _ in $(seq 60); do python3 -c "import socket,sys; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(('0.0.0.0', int(sys.argv[1])))" "$PORT" 2>/dev/null && break; sleep 1; done
"$SIM/bin/geniesim-host-env.sh" env SIM="$SIM" ASSETS_ROOT="$MAP_TO" CUROBO_GPU="$GPU" ${CUROBO_PYTHON:+CUROBO_PYTHON="$CUROBO_PYTHON"} ORACLE_CUROBO="${ORACLE_CUROBO:-1}" bash -c "cd '$BMKGEN_CODE' && exec env BMKGEN_CODE='$BMKGEN_CODE' python3 '$PLUGIN_ROOT/bmk_robot_galaxea_r1pro/oracle_server.py' --plan '$PLAN' --port $PORT --policy $POLICY --log '$W/oracle.jsonl'" > "$W/oracle.log" 2>&1 &
SRV=$!
for _ in $(seq 60); do grep -q "listening on" "$W/oracle.log" 2>/dev/null && break; kill -0 $SRV 2>/dev/null || break; sleep 1; done
if ! grep -q "listening on" "$W/oracle.log"; then
  echo "oracle server did not start" > "$W/preflight_failed"; tail -20 "$W/oracle.log" >> "$W/preflight_failed"; kill $SRV 2>/dev/null; exit 3
fi
VID=(); [ "${VIDEO:-1}" = 1 ] && VID=(--video "$W/video" --video-cams third,head --video-size "${VIDEO_SIZE:-1280x960}" --video-fps "${VIDEO_FPS:-15}")
# the head camera's mount comes from the interface spec of this end effector
case "$HAND_CFG" in *gripper*) IFACE=configs/r1pro_gripper_interface.yaml ;; *) IFACE=configs/r1pro_interface.yaml ;; esac
[ -f "$EVAL_CODE/$IFACE" ] && VID+=(--interface "$EVAL_CODE/$IFACE")
"$SIM/bin/geniesim-host-env.sh" env BMK_R1_VIDEO_CAMS="$VCAMS" BMK_GPU="$GPU" BMK_OUT="$W/hook" BMK_SPEC="$SPEC" BMK_CONTRACT="$CONTRACT" \
  BMK_BINDINGS="$(cat "$W/bindings.json")" \
  bash -c 'cd "$0" && exec python3 tools/r1pro/run_episode.py "$@"' \
  "$EVAL_CODE" --task "$TASK" --scene "$SCENE" --truth --hand-cfg "$HAND_CFG" --policy "127.0.0.1:$PORT" --max-s "$MAX_S" "${VID[@]}" > "$W/sim.log" 2>&1
echo $? > "$W/sim_rc"
date +%s > "$W/end_epoch"
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
if [ "${VIDEO:-1}" = 1 ] && [ -f "$W/video/frames.json" ]; then
  "$SIM/bin/geniesim-host-env.sh" env SIM="$SIM" python3 "$PLUGIN_ROOT/tools/join_video.py" "$W/video" "$W/episode.mp4" >> "$W/sim.log" 2>&1 \
    || echo "join_video failed, see sim.log"
fi
grep -E "RESULT_DIR|done:" "$W/sim.log" | tail -2
