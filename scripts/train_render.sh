#!/bin/bash

# Parse command line arguments (or fall back to default paths)
if [ $# -ge 2 ]; then
    DATA_DIR="$1"
    RESULTS_DIR="$2"
else
    DATA_DIR="UM_dataset_matlab/data/uxo_sonarsplat_floor"
    RESULTS_DIR="UM_dataset_matlab/data/uxo_sonarsplat_floor/results/ply_map"
fi

TB_PORT=6006
TMUX_SESSION="sonarsplat_tb"
TB_DIR="${RESULTS_DIR}/tb"

mkdir -p "$TB_DIR"

# Launch TensorBoard in tmux
if command -v tmux &> /dev/null; then
    tmux kill-session -t "$TMUX_SESSION" 2>/dev/null
    tmux new-session -d -s "$TMUX_SESSION" "tensorboard --logdir='$TB_DIR' --port=$TB_PORT --bind_all"
    echo "================================================================="
    echo "TensorBoard launched in tmux session: '$TMUX_SESSION'"
    echo "Logs directory: $TB_DIR"
    echo "URL: http://localhost:$TB_PORT"
    echo "================================================================="
else
    tensorboard --logdir="$TB_DIR" --port=$TB_PORT --bind_all &
fi

# All training hyperparameters are configured inside Config in Python!
python3 examples/sonar_render_trainer.py "prune_only" \
    --data_dir "$DATA_DIR" \
    --result_dir "$RESULTS_DIR"\
    --init_type ply \
    --init_ply_path "/home/guilherme/git/sonar_splat_render/blender/blender_uxo_sonarsplat/uxo_tank_scene.ply" 