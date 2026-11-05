#!/bin/bash
# Per-house data construction. Two passes per house, with the per-jid asset pass
# (build_assets.sh) in between:
#
#   build_house.sh scene   HOUSE   layout, room geometry, furnished + empty renders, room fit,
#                                  furniture conversion, first bake (on the converted assets)
#   build_assets.sh        JID     lit asset, PUP pruning      (once per jid, after all houses
#                                                               using it ran `scene`)
#   build_house.sh compose HOUSE   bake on the pruned assets, composition with the layout
#
# Every step skips when its output exists, so an interrupted run can simply be restarted.
# Run from anywhere; GPU steps use the device(s) in CUDA_VISIBLE_DEVICES.
#
# Environment:
#   FRONT_JSON_DIR  3D-FRONT house jsons            (<dir>/<house>.json)
#   FUTURE_DIR      3D-FUTURE-model                 (<dir>/<jid>/raw_model.obj)
#   TEXTURE_DIR     3D-FRONT-texture
#   BLENDER         Blender 4.2.1 install used by BlenderProc (--custom-blender-path)
#   OUT_ROOT        output root
#   PYTHON          python of the training environment (default: python)
#   CPU_THREADS     Blender CPU threads per render (default: 16)
set -euo pipefail
STAGE=$1; H=$2
: "${FRONT_JSON_DIR:?}" "${FUTURE_DIR:?}" "${TEXTURE_DIR:?}" "${BLENDER:?}" "${OUT_ROOT:?}"
PYTHON=${PYTHON:-python}
CPU_THREADS=${CPU_THREADS:-16}
REPO=$(cd "$(dirname "$0")/.." && pwd)
DC=$REPO/data_construction
cd "$REPO"
O=$OUT_ROOT
FRONT=(--front-json "$FRONT_JSON_DIR/$H.json" --future-dir "$FUTURE_DIR" --texture-dir "$TEXTURE_DIR")
bp() { blenderproc run --custom-blender-path "$BLENDER" "$@"; }
have_ckpt() { compgen -G "$1/*/point_cloud/*/ckpt.pth" > /dev/null; }
# bake OUT_DIR [bake_furniture flags...]: written to OUT_DIR.tmp, then moved into place
bake() {
  local out=$1; shift
  [ -d "$out" ] && return 0
  rm -rf "$out.tmp"
  $PYTHON -m data_construction.bake_furniture --house "$H" --rend "$O/rend_full/$H" \
    --layout "$LAY" --out "$out.tmp" "$@"
  mv "$out.tmp" "$out"
}

# render HOUSE OUT_DIR [extra render_front3d flags...]
render() {
  local out=$1; shift
  [ -f "$out/transforms.json" ] && return 0
  local tmp; tmp=$(mktemp -d)
  bp "$DC/render_front3d.py" -- "${FRONT[@]}" --output-dir "$tmp" \
    --res 960 --samples 16 --black-world --all-rooms --semantics --gpu --no-background \
    --traj-furniture-orbit 4 --traj-lookahead-m 3.0 --cpu-threads "$CPU_THREADS" "$@"
  $PYTHON -m data_construction.export_transforms --raw-dir "$tmp" --out-dir "$out"
}

LAY=$O/layout/$H.json
case "$STAGE" in
scene)
  # 1. layout: which instances are furniture, their world matrices
  [ -f "$LAY" ] || bp "$DC/dump_layout.py" -- "${FRONT[@]}" --out "$LAY"
  # 2. empty-room surface samples (mesh seeds of the room fit)
  GEO=$O/geom_empty/$H.npz
  [ -f "$GEO" ] || bp "$DC/dump_scene_geometry.py" -- "${FRONT[@]}" --out "$GEO" --empty-room "$LAY"
  # 3. furnished renders (colour source of the furniture bake)
  render "$O/rend_full/$H" --views-per-100m2 100 --min-views 150 --max-views 400 \
    --traj-extra-coverage 75
  # 4. empty-room renders (supervision of the room fit)
  render "$O/rend_empty/$H" --views-per-100m2 175 --min-views 120 --max-views 600 \
    --traj-extra-coverage 150 --empty-room "$LAY"
  # 5. empty-room fit
  have_ckpt "$O/fit_empty/$H" || $PYTHON -m data_construction.fit_room \
    --scene-dir "$O/rend_empty/$H" --init-from-mesh "$GEO" --out-dir "$O/fit_empty/$H" \
    --holdout 68 --iters 35000 --prune-until 17500 --opacity-reset-until 8750 \
    --prune-underobserved 12 --refine-seed-color 3000 --freeze-by-grad 2000 \
    --noprune-opacity-floor 0.60 --noprune-min-scale 0.018 --struct-only-scale \
    --keep-all-mesh --color-lock-obs 8 --sh-lock-obs 32 --sh-clamp 0.3 --lum-smooth-obs 12 \
    --struct-albedo-gain --first-hit-color-grad
  # 6. convert this house's furniture meshes (shared per-jid library; no-op for done jids)
  JIDS=$(mktemp)
  $PYTHON - "$LAY" > "$JIDS" <<'PY'
import json, sys
lay = json.load(open(sys.argv[1]))
print("\n".join(sorted({i["jid"] for i in lay["instances"]
                        if i["role"] in ("extract", "lamp_hide") and i["jid"]})))
PY
  $PYTHON -m data_construction.mesh_to_gaussians --jid-list "$JIDS" --future-dir "$FUTURE_DIR" \
    --out-dir "$O/furniture/converted" \
    --per-meter 140 --max-aspect 4 --max-scale 0.02 --overlap 2.0 || true  # missing meshes are skipped
  rm -f "$JIDS"
  # 7. first bake: per-instance lighting on the converted assets (input of the lit assets)
  bake "$O/furniture/baked_converted/$H" --furn-dir "$O/furniture/converted"
  ;;
compose)
  # 8. final bake on the pruned assets
  bake "$O/furniture/baked/$H" --furn-dir "$O/furniture/pruned"
  # 9. composition: room fit + furniture, contact fixes, per-Gaussian semantics
  have_ckpt "$O/compose/$H" || $PYTHON -m data_construction.compose_scene \
    --house "$H" --empty-fit "$O/fit_empty" --layout "$LAY" \
    --furn-dir "$O/furniture/baked/$H" --out "$O/compose" \
    --tokenizer-priority furniture --contact-retile 0.10 --contact-clear 0.03 \
    --contact-trim 0.02 --contact-trim-radius 0.10
  ;;
*)
  echo "usage: build_house.sh {scene|compose} HOUSE" >&2; exit 2 ;;
esac
echo "BUILD_HOUSE_DONE $STAGE $H"
