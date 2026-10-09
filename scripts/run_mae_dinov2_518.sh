#!/usr/bin/env bash
# Native-518 MAE on official DINOv2 ViT-L/14: last-2, then Q/V LoRA, then frozen M2F 1000×3 each.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=/dev/null
source "$ROOT/scripts/paths.env"

DATA=/workspace/mae_ssl_data
PRETRAIN=/workspace/checkpoints/dinov2_vitl14_pretrain.pth
SSL_LAST2="$ROOT/work_dirs/mae_dinov2_518_ssl"
SSL_LORA="$ROOT/work_dirs/mae_dinov2_518_lora_ssl"
CKPT_LAST2=/workspace/checkpoints/for_m2f/mae_dinov2_518_vitl14.pth
CKPT_LORA=/workspace/checkpoints/for_m2f/mae_dinov2_518_lora_vitl14.pth
WORK_ROOT="$ROOT/work_dirs/mae_dinov2_518_m2f"
QUEUE="$ROOT/scripts/mae_518.queue"
LOG="$SSL_LAST2/orchestrate.log"

mkdir -p "$DATA/train" "$SSL_LAST2" "$SSL_LORA" "$WORK_ROOT" "$(dirname "$QUEUE")"
ln -sfn /workspace/NR_data1/tree "$DATA/train/cls"

source /venv/main/bin/activate
export PYTHONPATH="$ROOT/mae_ssl:$ROOT/dinov2:$ROOT/dinov2_ssl${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/mae_ssl"

run_ssl() {
  local out="$1"
  shift
  echo "[$(date -Is)] SSL start out=$out $*"
  torchrun --standalone --nproc_per_node=4 train_mae_dinov2.py \
    --data-path "$DATA" \
    --output-dir "$out" \
    --pretrained "$PRETRAIN" \
    --img-size 518 \
    --epochs 20 \
    --warmup-epochs 2 \
    --batch-size 16 \
    --accum 2 \
    --blr 1.5e-4 \
    --mask-ratio 0.75 \
    --grad-checkpoint \
    --decoder-depth 8 \
    --interp-alpha 0.3 \
    --save-every 4 \
    "$@"
  echo "[$(date -Is)] SSL done out=$out"
}

if [[ ! -f "$SSL_LAST2/.done" ]]; then
  run_ssl "$SSL_LAST2" --unfreeze-last-blocks 2
else
  echo "skip last-2 SSL (.done)"
fi
python -c "
from pathlib import Path
import shutil
src=Path('$SSL_LAST2')
shutil.copy2(src/'encoder_m2f.pth', '$CKPT_LAST2')
print('copied last-2', '$CKPT_LAST2')
"

if [[ ! -f "$SSL_LORA/.done" ]]; then
  run_ssl "$SSL_LORA" --lora --lora-rank 16 --lora-alpha 16 --lora-last-blocks 4
else
  echo "skip lora SSL (.done)"
fi
python -c "
from pathlib import Path
import shutil
src=Path('$SSL_LORA')
shutil.copy2(src/'encoder_m2f.pth', '$CKPT_LORA')
print('copied lora', '$CKPT_LORA')
"

export WORK_ROOT_OVERRIDE="$WORK_ROOT"
export QUEUE="$QUEUE"
export LOG_ROOT="$WORK_ROOT/_queue_logs"
export SESSION="${SESSION:-mae_dinov2_518_m2f}"
mkdir -p "$LOG_ROOT"
: > "$QUEUE"
for seed in 42 123 456; do
  echo "mae518 1000 ${seed} ${CKPT_LAST2}" >> "$QUEUE"
  echo "mae518lora 1000 ${seed} ${CKPT_LORA}" >> "$QUEUE"
done
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session $SESSION already exists"
  exit 0
fi
n_gpu="$("$VENV/bin/python" -c 'import torch; print(torch.cuda.device_count())')"
[[ -n "$n_gpu" && "$n_gpu" -ge 1 ]] || n_gpu=1
ENV_EXPORT="export WORK_ROOT_OVERRIDE='$WORK_ROOT' QUEUE_OVERRIDE='$QUEUE' LOG_ROOT_OVERRIDE='$LOG_ROOT'"
tmux new-session -d -s "$SESSION" -n "gpu0" "$ENV_EXPORT; bash $ROOT/scripts/gpu_worker.sh 0; echo worker0_exit; exec bash"
for ((g=1; g<n_gpu; g++)); do
  tmux new-window -t "$SESSION" -n "gpu${g}" "$ENV_EXPORT; bash $ROOT/scripts/gpu_worker.sh ${g}; echo worker${g}_exit; exec bash"
done
echo "Queued 6 M2F jobs in $QUEUE; tmux $SESSION"
