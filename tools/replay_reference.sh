#!/usr/bin/env bash
# Replay the reference solution of ONE layout of an installed R1 Pro evaluation package (e.g. HotelBench) inside the
# evaluation container: this plugin's oracle server (plan = the package's ref/plans file) drives the evaluate_sim_bmk
# R1 Pro runner, judged online with the package's card / contract / bindings.
#
#   replay_reference.sh <manifest.json> <task> <out_dir> [port] [gpu]
#
#   manifest.json  configs/bmkgen/<project>/manifest.json of the evaluate_sim_bmk checkout the package was installed into
#   task           a "task" of that manifest, e.g. bmkgen_hotel_room_tidy_r1pro_room_tidy_l0
#   out_dir        new directory: oracle.log / oracle.jsonl (server), sim.log (runner), video/, result.json
#   port           oracle server port (default 29300), gpu: GPU index (default 0)
#
# env  CODE           evaluate_sim_bmk checkout (required)
#      BMKGEN_CODE    generative-sim-bmk checkout (default: the repo this plugin sits in, <repo>/robots/galaxea_r1pro)
#      SIM            simulator root in the image (default /opt/bmksim)
#      ORACLE_CUROBO  0 (default): IK + interpolation. 1: cuRobo MotionGen (needs a cuRobo venv; the image has none)
#      VIDEO          1 (default): frames + mp4 under out_dir/video; 0: no video
# exit 0 = judged success, 1 = judged failure / runner error, 3 = could not start
set -uo pipefail
[ $# -ge 3 ] || { sed -n '2,19p' "$0"; exit 2; }
MAN=$1; TASK=$2; W=$3; PORT=${4:-29300}; GPU=${5:-0}
PLUGIN=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BMKGEN=${BMKGEN_CODE:-$(cd "$PLUGIN/../.." && pwd)}
SIM=${SIM:-/opt/bmksim}; CODE=${CODE:?set CODE=<evaluate_sim_bmk checkout>}
PY=/usr/bin/python3.12
[ -d "$BMKGEN/bmkgen" ] || { echo "BMKGEN_CODE=$BMKGEN has no bmkgen/ (set BMKGEN_CODE)"; exit 3; }
mkdir -p "$W"
read -r SCENE SPEC CONTRACT PLAN TMAX STANCE < <(CODE="$CODE" $PY "$CODE/tools/r1pro/a2a/episode_args.py" "$MAN" "$TASK" "$W/bindings.json" "" /geniesim_assets)
[ -n "${STANCE:-}" ] || { echo "manifest lookup failed: $TASK in $MAN" | tee "$W/preflight_failed"; exit 3; }
eval "$($PY - "$MAN" "$TASK" <<'PY'
import json, shlex, sys
e = [x for x in json.load(open(sys.argv[1])) if x["task"] == sys.argv[2]][0]
print("HAND=" + shlex.quote(e.get("hand_cfg") or "configs/r1pro_gripper.json"))
print("VCAMS=" + shlex.quote(json.dumps(e["video_cams"]) if e.get("video_cams") else ""))
PY
)"
VID=(); [ "${VIDEO:-1}" = 1 ] && VID=(--video "$W/video")
date +%s > "$W/start_epoch"
"$SIM/bin/geniesim-host-env.sh" env SIM="$SIM" ASSETS_ROOT=/geniesim_assets CUROBO_GPU="$GPU" ORACLE_CUROBO="${ORACLE_CUROBO:-0}" \
  bash -c "cd '$BMKGEN' && exec env BMKGEN_CODE='$BMKGEN' PYTHONPATH='$PLUGIN' python3 '$PLUGIN/bmk_robot_galaxea_r1pro/oracle_server.py' --plan '$PLAN' --port $PORT --policy oracle --log '$W/oracle.jsonl'" > "$W/oracle.log" 2>&1 &
SRV=$!
for _ in $(seq 90); do grep -q "listening on" "$W/oracle.log" 2>/dev/null && break; kill -0 $SRV 2>/dev/null || break; sleep 1; done
if ! grep -q "listening on" "$W/oracle.log"; then
  { echo "oracle server did not start"; tail -30 "$W/oracle.log"; } | tee "$W/preflight_failed"; kill $SRV 2>/dev/null; exit 3
fi
"$SIM/bin/geniesim-host-env.sh" env BMK_GPU="$GPU" BMK_OUT="$W/hook" BMK_SPEC="$SPEC" BMK_CONTRACT="$CONTRACT" \
  BMK_BINDINGS="$(cat "$W/bindings.json")" BMK_R1_VIDEO_CAMS="$VCAMS" \
  bash -c 'cd "$0" && exec python3 tools/r1pro/run_episode.py "$@"' \
  "$CODE" --task "$TASK" --scene "$SCENE" --truth --hand-cfg "$CODE/$HAND" --policy "127.0.0.1:$PORT" --max-s "$TMAX" "${VID[@]}" > "$W/sim.log" 2>&1
echo $? > "$W/sim_rc"; date +%s > "$W/end_epoch"
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
DONE=$(grep -E "done:" "$W/sim.log" | tail -1)
echo "${DONE:-no done: line, see $W/sim.log}"
$PY - "$W" "$TASK" "$DONE" <<'PY'
import json, re, sys
w, task, done = sys.argv[1:4]
m = re.search(r"sim ([0-9.]+) s", done); ok = "judge success=True" in done
r = re.search(r"end_reason=(\S+)", done)
json.dump({"task": task, "success": ok, "sim_s": float(m.group(1)) if m else None,
           "end_reason": r.group(1) if r else None}, open(f"{w}/result.json", "w"), indent=1)
PY
grep -q "judge success=True" <<< "$DONE"
