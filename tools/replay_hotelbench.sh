#!/usr/bin/env bash
# Replay the reference solutions of every layout of the given R1 Pro manifests one after the other (one simulator at a
# time) and print a summary table. Without manifests: the five HotelBench-R1Pro tasks (7 layouts).
#
#   replay_hotelbench.sh <out_root> [manifest.json ...]
#
# env as tools/replay_reference.sh (CODE required); GPU (default 0), PORT_BASE (default 29300),
#     ASSETS (default /geniesim_assets), ALLOW_CHANGED_ASSETS=1 to run although the delivered assets were changed
set -uo pipefail
[ $# -ge 1 ] || { sed -n '2,8p' "$0"; exit 2; }
OUT=$1; shift
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE=${CODE:?set CODE=<evaluate_sim_bmk checkout>}
B=$CODE/configs/bmkgen
MANS=("$@")
[ ${#MANS[@]} -gt 0 ] || MANS=(
  "$B/hotel_tidy_mid_r1pro__hotel_tidy_mid/manifest.json"                                   # T1 room put-away, L0-L2
  "$B/lobby_serve_round_r1pro__serve_hot_drink/manifest.json"                               # T2 hot drink serving
  "$B/hotel_room_tidy_r1pro__room_tidy/manifest.json"                                       # T3 can sweep
  "$B/hotel_room_sweep_r1pro__room_sweep/manifest.json"                                     # T4 table sweep
  "$B/hotel_lobby_serve_r1pro__pour__coconut_milk_bottle__cup__S05__tray/manifest.json"     # T5 coconut milk pour
)
mkdir -p "$OUT"
# The asset root must be the one built from the delivery (benchmark assets/ + the task packs): check the delivered base
# assets are unchanged and say if anything else (e.g. another vendor's asset library) was put next to them.
A=${ASSETS:-/geniesim_assets}
if [ -f "$A/SHA256SUMS" ]; then
  if (cd "$A" && sha256sum -c --quiet SHA256SUMS); then echo "asset root $A: delivered base assets unchanged"
  else echo "asset root $A: delivered base assets were changed (lines above); results are not comparable"; [ "${ALLOW_CHANGED_ASSETS:-0}" = 1 ] || exit 3; fi
else
  echo "WARNING: $A/SHA256SUMS missing: copy the benchmark's assets/ (with its SHA256SUMS) into the asset root"
fi
EXTRA=$( { ls -A "$A" | grep -vxE 'bmkgen_out|objects|robot|simready|SHA256SUMS|\.bmk_installed'; ls -A "$A/robot" 2>/dev/null | grep -vx galaxea_r1pro | sed 's,^,robot/,'; } | tr '\n' ' ')
[ -z "$EXTRA" ] || echo "NOTE: not part of the delivered benchmark, not used by these tasks: $EXTRA"
i=0; fail=0
for m in "${MANS[@]}"; do
  [ -f "$m" ] || { echo "missing manifest $m (package not installed?)"; fail=1; continue; }
  for t in $(/usr/bin/python3.12 -c 'import json,sys; print(" ".join(e["task"] for e in json.load(open(sys.argv[1]))))' "$m"); do
    echo "== $t $(date +%T)"
    bash "$HERE/replay_reference.sh" "$m" "$t" "$OUT/$t" $(( ${PORT_BASE:-29300} + 10 * i )) "${GPU:-0}" || fail=1
    i=$((i + 1))
  done
done
/usr/bin/python3.12 - "$OUT" <<'PY'
import json, pathlib, sys
rows = [json.loads(p.read_text()) for p in sorted(pathlib.Path(sys.argv[1]).glob("*/result.json"))]
print(f"\n{'task':78s} {'success':8s} {'sim_s':>7s}")
for r in rows:
    print(f"{r['task']:78s} {str(r['success']):8s} {r['sim_s'] if r['sim_s'] is not None else '-':>7}")
print(f"{sum(r['success'] for r in rows)}/{len(rows)} succeeded")
PY
exit $fail
