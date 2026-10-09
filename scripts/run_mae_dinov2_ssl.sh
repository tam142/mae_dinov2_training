#!/usr/bin/env bash
# MAE reconstruction on official DINOv2 ViT-L/14, then frozen Mask2Former 1000×3.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=/dev/null
source "$ROOT/scripts/paths.env"

SSL_DIR="$ROOT/work_dirs/mae_dinov2_ssl"
DATA=/workspace/mae_ssl_data
PRETRAIN=/workspace/checkpoints/dinov2_vitl14_pretrain.pth
CKPT_RAW=/workspace/checkpoints/for_m2f/mae_dinov2_vitl14_raw.pth
CKPT_SSL=/workspace/checkpoints/for_m2f/mae_dinov2_vitl14.pth

mkdir -p "$DATA/train" "$SSL_DIR"
ln -sfn /workspace/NR_data1/tree "$DATA/train/cls"

source /venv/main/bin/activate
export PYTHONPATH="$ROOT/mae_ssl:$ROOT/dinov2:$ROOT/dinov2_ssl${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/mae_ssl"

echo "[$(date -Is)] MAE-on-DINOv2 SSL start"
torchrun --standalone --nproc_per_node=4 train_mae_dinov2.py \
  --data-path "$DATA" \
  --output-dir "$SSL_DIR" \
  --pretrained "$PRETRAIN" \
  --epochs 20 \
  --warmup-epochs 2 \
  --batch-size 32 \
  --blr 1.5e-4 \
  --mask-ratio 0.75 \
  --unfreeze-last-blocks 2 \
  --interp-alpha 0.3 \
  --save-every 5
echo "[$(date -Is)] MAE-on-DINOv2 SSL done"

python -c "
from pathlib import Path
import shutil
src=Path('$SSL_DIR')
shutil.copy2(src/'encoder_m2f.pth', '$CKPT_RAW')
shutil.copy2(src/'encoder_m2f_interp_a0.3.pth', '$CKPT_SSL')
print('copied encoders')
"

export WORK_ROOT_OVERRIDE="$ROOT/work_dirs/mae_dinov2_m2f"
export QUEUE="$ROOT/scripts/mae_dinov2.queue"
export LOG_ROOT="$WORK_ROOT_OVERRIDE/_queue_logs"
export SESSION="${SESSION:-mae_dinov2_m2f}"
mkdir -p "$WORK_ROOT_OVERRIDE" "$LOG_ROOT" "$(dirname "$QUEUE")"
: > "$QUEUE"
for seed in 42 123 456; do
  echo "mae_dino 1000 ${seed} ${CKPT_SSL}" >> "$QUEUE"
done
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session $SESSION already exists"
  exit 0
fi
n_gpu="$("$VENV/bin/python" -c 'import torch; print(torch.cuda.device_count())')"
[[ -n "$n_gpu" && "$n_gpu" -ge 1 ]] || n_gpu=1
ENV_EXPORT="export WORK_ROOT_OVERRIDE='$WORK_ROOT_OVERRIDE' QUEUE_OVERRIDE='$QUEUE' LOG_ROOT_OVERRIDE='$LOG_ROOT'"
tmux new-session -d -s "$SESSION" -n "gpu0" "$ENV_EXPORT; bash $ROOT/scripts/gpu_worker.sh 0; echo worker0_exit; exec bash"
for ((g=1; g<n_gpu; g++)); do
  tmux new-window -t "$SESSION" -n "gpu${g}" "$ENV_EXPORT; bash $ROOT/scripts/gpu_worker.sh ${g}; echo worker${g}_exit; exec bash"
done
echo "Queued M2F jobs in $QUEUE; tmux $SESSION"
