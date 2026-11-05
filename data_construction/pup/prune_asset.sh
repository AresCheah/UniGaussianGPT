#!/bin/bash
# Prune one lit furniture asset with patched PUP 3D-GS: two rounds of Fisher pruning, each
# followed by 5,000 fine-tuning steps on the orbit renders (degree-0 colour, white background),
# with voxel-stratified pruning over 2.5 cm voxels and scales clamped to 5 cm.
#
# usage: prune_asset.sh JID SCENE_DIR PUP_DIR [R1] [R2]     (GPU: CUDA_VISIBLE_DEVICES)
#   SCENE_DIR  make_pup_scene.py output for this jid (data/ + model/)
#   PUP_DIR    gaussian-splatting-pup checkout with apply_patches.py applied and its
#              submodules built
#   R1, R2     prune fraction of round 1 and round 2
# Output: SCENE_DIR/pupv_r2/point_cloud/iteration_35000/{point_cloud.ply,src_idx.npy}
set -u
JID=$1; S=$2; PUP=$3; R1=${4:-0.80}; R2=${5:-0.40}
PYTHON=${PYTHON:-python}
export SCALE_CAP_M=0.05 PRUNE_VOXEL_M=0.025
export PYTHONPATH=$PUP/submodules/diff-gaussian-rasterization:$PUP/submodules/rasterization_and_pup_fisher:$PUP/submodules/compress-diff-gaussian-rasterization${PYTHONPATH:+:$PYTHONPATH}
PORT=${PORT:-$((6400 + RANDOM % 2000))}   # PUP binds a viewer port; keep parallel runs apart
cd "$PUP" || exit 1
# --first_iter 30000 (apply_patches.py) lets round 2 restart the 30,001-35,000 schedule
for R in 1 2; do
  if [ $R = 1 ]; then P=$R1; SRC=$S/model/point_cloud/iteration_30000/point_cloud.ply; D=$S/pupv_r1
  else P=$R2; SRC=$S/pupv_r1/point_cloud/iteration_35000/point_cloud.ply; D=$S/pupv_r2; fi
  mkdir -p $D/point_cloud/iteration_30000
  $PYTHON prune_finetune.py \
    -s $S/data -m $D --start_pointcloud $SRC --first_iter 30000 --eval -w --sh_degree 0 \
    --prune_percent $P --prune_iterations 30001 \
    --position_lr_max_steps 35000 --iterations 35000 --save_iterations 35000 \
    --checkpoint_iterations 0 --test_iterations 0 \
    --prune_type fisher --fisher_resolution 4 --port $((PORT + R)) \
    || { echo "PRUNE_FAIL round $R $JID"; exit 1; }
done
echo "PRUNE_DONE $JID"
