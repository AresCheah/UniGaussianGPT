#!/bin/bash
# Per-jid furniture pruning (between `build_house.sh scene` and `build_house.sh compose`):
# lit asset from the median-brightness baked instance -> orbit renders -> two rounds of
# patched PUP 3D-GS -> pruned asset with texture albedo, under $OUT_ROOT/furniture/pruned/.
#
#   build_assets.sh JID
#
# Environment: OUT_ROOT, PYTHON (as for build_house.sh), PUP_DIR (gaussian-splatting-pup
# checkout at aacf016 with pup/apply_patches.py applied), KEEP_PUP_SCENE=1 keeps the renders.
set -euo pipefail
JID=$1
: "${OUT_ROOT:?}" "${PUP_DIR:?}"
PYTHON=${PYTHON:-python}
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
F=$OUT_ROOT/furniture
OUT=$F/pruned/$JID.npz
[ -f "$OUT" ] && { echo "BUILD_ASSET_DONE $JID (exists)"; exit 0; }
SC=$F/pup_scene/$JID
$PYTHON -m data_construction.pup.make_lit_asset --jid "$JID" --assets "$F/converted" \
  --baked-root "$F/baked_converted" --out "$F/lit/$JID.npz"
$PYTHON -m data_construction.pup.make_pup_scene --asset "$F/lit/$JID.npz" --out "$SC"
PYTHON=$PYTHON bash data_construction/pup/prune_asset.sh "$JID" "$SC" "$PUP_DIR" 0.80 0.40
$PYTHON -m data_construction.pup.ply_to_npz \
  --ply "$SC/pupv_r2/point_cloud/iteration_35000/point_cloud.ply" \
  --albedo-asset "$F/converted/$JID.npz" --out "$OUT"
[ "${KEEP_PUP_SCENE:-0}" = 1 ] || rm -rf "$SC"
echo "BUILD_ASSET_DONE $JID"
