#!/bin/bash
# Fetch the original robot models into <assets_root>/robot/galaxea_r1pro/ (nothing of them is redistributed here):
#   r1pro/          Galaxea R1 Pro (USD + URDF + cuRobo configs, MIT) from the BEHAVIOR-1K robot assets on Hugging Face
#   wuji_hand2_2/   Wuji Hand 2.2 (github wuji-technology/wuji-description, MIT), release v2026.12.7 (the one tested)
# usage: tools/download_assets.sh <assets_root>        then: python tools/build_r1pro_wuji.py --root <assets_root>/robot/galaxea_r1pro
# needs: python3 with huggingface_hub, git. Model files only, nothing from them is executed.
set -eu
ROOT=${1:?usage: download_assets.sh <assets_root>}
D="$ROOT/robot/galaxea_r1pro"
# A benchmark delivered with its own robot model (e.g. HotelBench-R1Pro assets/robot/galaxea_r1pro) must not be replaced:
# its reference solutions were accepted with that model. FORCE=1 replaces r1pro/ anyway.
if [ -e "$D/r1pro" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "$D/r1pro exists (robot model delivered with the benchmark?): nothing downloaded. FORCE=1 to replace it."; exit 1
fi
TMP=$(mktemp -d)
mkdir -p "$D"
python3 -c "
from huggingface_hub import snapshot_download
print(snapshot_download('behavior-1k/omnigibson-robot-assets', repo_type='dataset',
                        allow_patterns=['models/r1pro/*', 'models/r1pro/**', 'LICENSE*', 'README*'], local_dir='$TMP/hf'))"
rm -rf "$D/r1pro" && cp -r "$TMP/hf/models/r1pro" "$D/r1pro"
cp "$TMP"/hf/LICENSE* "$D/r1pro/" 2>/dev/null || true
if [ ! -d "$D/wuji_hand2_2" ]; then
  git clone --depth 1 --branch v2026.12.7 https://github.com/wuji-technology/wuji-description.git "$D/wuji_hand2_2" \
    || { echo "tag v2026.12.7 not found: cloning the default branch (check hand2/hand2_2 paths)"; \
         git clone --depth 1 https://github.com/wuji-technology/wuji-description.git "$D/wuji_hand2_2"; }
fi
rm -rf "$TMP"
ls "$D/r1pro/urdf/r1pro_original_mirror.urdf" "$D/r1pro/usd/r1pro.usda" \
   "$D/wuji_hand2_2/hand2/hand2_2/body/usd/right/wujihand2_2.usd"
echo "ok: now python tools/build_r1pro_wuji.py --root $D"
