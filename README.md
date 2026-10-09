# MAE continue-pretrain on DINOv2 ViT-L/14

Canopy MAE (Facebook reconstruction, not DINO) on the **official DINOv2** encoder, then export a Mask2Former / ViT-Adapter backbone.

Weights are **not** in this repo (each encoder is ~1.2 GB; GitHub will reject them). On the Vast box they live at `/workspace/checkpoints/for_m2f/`. A download tar is `dinov2_eval_notebook/work_dirs/mae_dinov2_ssl_bundle.tar`.

## Needs

- PyTorch + torchvision + timm
- [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) on `PYTHONPATH` or `DINOV2_ROOT`
- Official checkpoint `dinov2_vitl14_pretrain.pth`
- Unlabeled RGB folder as ImageFolder (`<data>/train/<class>/*.jpg`)

## Train

```bash
export DINOV2_ROOT=/path/to/dinov2
cd mae_ssl
torchrun --standalone --nproc_per_node=4 train_mae_dinov2.py \
  --data-path /path/to/mae_ssl_data \
  --pretrained /path/to/dinov2_vitl14_pretrain.pth \
  --output-dir ./out_518_lora \
  --img-size 518 --epochs 20 --warmup-epochs 2 \
  --batch-size 16 --accum 2 --blr 1.5e-4 \
  --mask-ratio 0.5 --crop-scale 0.5 1.0 \
  --grad-checkpoint --decoder-depth 8 \
  --lora --lora-rank 16 --lora-alpha 16 --lora-last-blocks 4 \
  --lora-lr-mult 3.0 --decoder-lr-mult 0.1 --decoder-freeze-after 2
```

Last-2 blocks instead of LoRA: `--unfreeze-last-blocks 2` and drop `--lora`.

Writes `encoder_m2f.pth` (raw merge) and `encoder_m2f_interp_a0.3.pth` (WiSE-FT mix). Frozen Mask2Former used the **raw** file.

Instance launch scripts (paths hard-coded to that box): `scripts/run_mae_dinov2_*.sh`.

## Checkpoints produced here

| File | Recipe |
|---|---|
| `mae_dinov2_vitl14.pth` | 224, last-2, mix α=0.3 |
| `mae_dinov2_vitl14_raw.pth` | 224, last-2, unmixed |
| `mae_dinov2_518_vitl14.pth` | 518, last-2 |
| `mae_dinov2_518_lora_vitl14.pth` | 518, Q/V LoRA last-4 |
| `mae_dinov2_518_lora_fix_vitl14.pth` | 518 LoRA + frozen LN, decoder freeze, mask 0.5 |

Logs: `logs/mae_dinov2_ssl/log.txt` (224), `logs/mae_dinov2_518_lora_fix_ssl/` (fix recipe). 518 last-2 / first-LoRA SSL dirs were pruned; only the `.pth` exports remain.
