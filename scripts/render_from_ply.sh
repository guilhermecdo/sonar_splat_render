#!/bin/bash

# ==============================================================================
# Render Sonar Image(s) from a .ply Point Cloud, Checkpoint Weight, Config.json, and Pose
# ==============================================================================

PLY_PATH="${1:-/home/guilherme/git/sonar_splat_render/blender/blender_uxo_sonarsplat/uxo_tank_scene_front.ply}"
CKPT_PATH="${2:-/home/guilherme/git/sonar_splat_render/UM_dataset_matlab/data/uxo_sonarsplat_floor/results/v1_speckle_noise/ckpts/ckpt_24999_rank0.pt}"
CONFIG_JSON="${3:-/home/guilherme/git/sonar_splat_render/UM_dataset_matlab/data/uxo_sonarsplat_floor/Config.json}"
POSE="${4:-/home/guilherme/git/sonar_splat_render/blender/blender_uxo_sonarsplat/Data}"
#POSE="${4:-1.0, 0.0, 0.5, 90.0, 0.0, 90.0}"
OUTPUT_DIR="${5:-./rendered_sonar_output}"

python3 examples/render_from_ply.py \
    --ply_path "$PLY_PATH" \
    --ckpt_path "$CKPT_PATH" \
    --config_json "$CONFIG_JSON" \
    --pose "$POSE" \
    --output_dir "$OUTPUT_DIR" \
    --transfer_mode stats \
    --save_pkl

