#!/usr/bin/env bash
# Wait for leftover n=100 M2F jobs, then LoRA-MAE SSL (bugfix) @ 518 and frozen M2F 1000×3.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=/dev/null
source "$ROOT/scripts/paths.env"

DATA=/workspace/mae_ssl_data
PRETRAIN=/workspace/checkpoints/dinov2_vitl14_pretrain.pth
SSL_DIR="$ROOT/work_dirs/mae_dinov2_518_lora_fix_ssl"
CKPT=/workspace/checkpoints/for_m2f/mae_dinov2_518_lora_fix_vitl14.pth
WORK_ROOT="$ROOT/work_dirs/mae_dinov2_518_lora_fix_m2f"
QUEUE="$ROOT/scripts/mae_518_lora_fix.queue"
LOG="$SSL_DIR/orchestrate.log"

WAIT_DONE=(
  "$ROOT/work_dirs/mae_dinov2_518_m2f/mae518lora_n100_s123/.done"
  "$ROOT/work_dirs/mae_dinov2_518_m2f/mae518_n100_s456/.done"
  "$ROOT/work_dirs/mae_dinov2_518_m2f/mae518lora_n100_s456/.done"
)

mkdir -p "$DATA/train" "$SSL_DIR" "$WORK_ROOT" "$(dirname "$QUEUE")"
ln -sfn /workspace/NR_data1/tree "$DATA/train/cls"
exec > >(tee -a "$LOG") 2>&1

echo "[$(date -Is)] lora-fix orchestrate start"

for f in "${WAIT_DONE[@]}"; do
  echo "[$(date -Is)] wait $f"
  while [[ ! -f "$f" ]]; do
    sleep 30
  done
  echo "[$(date -Is)] ready $f"
done

# Extra: GPUs should drop the leftover M2F processes.
echo "[$(date -Is)] wait for GPU memory to drop"
for _ in $(seq 1 60); do
  busy="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)"
  if [[ "${busy:-0}" -eq 0 ]]; then
    break
  fi
  sleep 20
done
nvidia-smi --query-gpu=index,memory.used --format=csv || true

source /venv/main/bin/activate
export PYTHONPATH="$ROOT/mae_ssl:$ROOT/dinov2:$ROOT/dinov2_ssl${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT/mae_ssl"

if [[ ! -f "$SSL_DIR/.done" ]]; then
  echo "[$(date -Is)] SSL LoRA-fix start"
  torchrun --standalone --nproc_per_node=4 train_mae_dinov2.py \
    --data-path "$DATA" \
    --output-dir "$SSL_DIR" \
    --pretrained "$PRETRAIN" \
    --img-size 518 \
    --epochs 20 \
    --warmup-epochs 2 \
    --batch-size 16 \
    --accum 2 \
    --blr 1.5e-4 \
    --mask-ratio 0.5 \
    --crop-scale 0.5 1.0 \
    --grad-checkpoint \
    --decoder-depth 8 \
    --interp-alpha 0.3 \
    --save-every 4 \
    --lora --lora-rank 16 --lora-alpha 16 --lora-last-blocks 4 \
    --lora-lr-mult 3.0 \
    --decoder-lr-mult 0.1 \
    --decoder-freeze-after 2
  echo "[$(date -Is)] SSL LoRA-fix done"
else
  echo "skip SSL ($SSL_DIR/.done)"
fi

python - <<PY
from pathlib import Path
import shutil
src = Path("$SSL_DIR") / "encoder_m2f.pth"
shutil.copy2(src, "$CKPT")
print("copied", src, "->", "$CKPT")
PY

export WORK_ROOT_OVERRIDE="$WORK_ROOT"
export QUEUE="$QUEUE"
export LOG_ROOT="$WORK_ROOT/_queue_logs"
mkdir -p "$LOG_ROOT"
: > "$QUEUE"
for seed in 42 123 456; do
  echo "mae518lorafix 1000 ${seed} ${CKPT}" >> "$QUEUE"
done

SESSION="${SESSION:-mae_dinov2_518_lora_fix}"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux $SESSION already exists; queue written $QUEUE"
  exit 0
fi
n_gpu="$("$VENV/bin/python" -c 'import torch; print(torch.cuda.device_count())')"
[[ -n "$n_gpu" && "$n_gpu" -ge 1 ]] || n_gpu=1
ENV_EXPORT="export WORK_ROOT_OVERRIDE='$WORK_ROOT' QUEUE_OVERRIDE='$QUEUE' LOG_ROOT_OVERRIDE='$LOG_ROOT'"
tmux new-session -d -s "$SESSION" -n "gpu0" "$ENV_EXPORT; bash $ROOT/scripts/gpu_worker.sh 0; echo worker0_exit; exec bash"
for ((g=1; g<n_gpu; g++)); do
  tmux new-window -t "$SESSION" -n "gpu${g}" "$ENV_EXPORT; bash $ROOT/scripts/gpu_worker.sh ${g}; echo worker${g}_exit; exec bash"
done
echo "[$(date -Is)] queued 3 M2F jobs; tmux $SESSION"
