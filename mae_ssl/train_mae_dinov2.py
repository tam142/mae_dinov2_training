#!/usr/bin/env python3
"""MAE reconstruction continue-pretrain on official DINOv2 ViT-L/14."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, os.environ.get("DINOV2_ROOT", "/workspace/dinov2_eval_notebook/dinov2"))

from lora import attach_qv_lora, merge_lora_into_state_dict
from models_mae_dinov2 import MAEDinoViTL14
from weights import _load_official_flat, interpolate_pos_embed, mix_ssl_with_official, remap_ls_for_adapter


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", default="/workspace/mae_ssl_data")
    p.add_argument("--output-dir", default="/workspace/dinov2_eval_notebook/work_dirs/mae_dinov2_ssl")
    p.add_argument("--pretrained", default="/workspace/checkpoints/dinov2_vitl14_pretrain.pth")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--blr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--crop-scale", type=float, nargs=2, default=(0.2, 1.0))
    p.add_argument("--unfreeze-last-blocks", type=int, default=2)
    p.add_argument("--lora", action="store_true")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-last-blocks", type=int, default=4)
    p.add_argument("--lora-lr-mult", type=float, default=3.0)
    p.add_argument("--decoder-lr-mult", type=float, default=0.1)
    p.add_argument("--decoder-freeze-after", type=int, default=2, help="LoRA: freeze MAE decoder after this many epochs (0=never).")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--decoder-depth", type=int, default=8)
    p.add_argument("--interp-alpha", type=float, default=0.3)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0)
    return p.parse_args()


def is_main():
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0


def param_groups_weight_decay(model, weight_decay, lr, lora_lr_mult=3.0, decoder_lr_mult=0.1, lora=False):
    lora_ps, decay, no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if lora and "qv_lora" in name:
            lora_ps.append(p)
        elif p.ndim == 1 or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    if not lora:
        return [
            {"params": no_decay, "weight_decay": 0.0, "lr_base": lr},
            {"params": decay, "weight_decay": weight_decay, "lr_base": lr},
        ]
    groups = []
    if lora_ps:
        groups.append({"params": lora_ps, "weight_decay": 0.0, "lr_base": lr * lora_lr_mult, "name": "lora"})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "lr_base": lr * decoder_lr_mult, "name": "decoder_nd"})
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay, "lr_base": lr * decoder_lr_mult, "name": "decoder"})
    return groups


def cosine_lr(optimizer, epoch, epochs, warmup):
    if epoch < warmup:
        factor = (epoch + 1) / max(warmup, 1)
    else:
        t = (epoch - warmup) / max(epochs - warmup, 1)
        factor = 0.5 * (1.0 + math.cos(math.pi * t))
    shown = 0.0
    for g in optimizer.param_groups:
        g["lr"] = g["lr_base"] * factor
        if g.get("name") == "lora" or shown == 0.0:
            shown = g["lr"]
    return shown


def freeze_non_lora(model):
    core = model.module if isinstance(model, DDP) else model
    n = 0
    for name, p in core.named_parameters():
        if "qv_lora" in name:
            continue
        if p.requires_grad:
            p.requires_grad = False
            n += 1
    return n


def load_dino_encoder(model, path, n_patches):
    sd = _load_official_flat(path, n_patches)
    missing, unexpected = model.encoder.load_state_dict(sd, strict=False)
    if is_main():
        print(f"loaded DINOv2 encoder {path}")
        print(f"  missing={list(missing)[:8]} n={len(missing)}")
        print(f"  unexpected={list(unexpected)[:8]} n={len(unexpected)}")


def export_encoder(model, args, n_patches_out=37 * 37):
    core = model.module if isinstance(model, DDP) else model
    if args.lora:
        raw = merge_lora_into_state_dict(core.encoder)
    else:
        raw = {k: v.detach().cpu() for k, v in core.encoder.state_dict().items()}
    sd = remap_ls_for_adapter(raw)
    if "pos_embed" in sd and sd["pos_embed"].shape[1] != n_patches_out + 1:
        sd["pos_embed"] = interpolate_pos_embed(sd["pos_embed"], n_patches_out)
    out_dir = Path(args.output_dir)
    raw_path = out_dir / "encoder_m2f.pth"
    torch.save(sd, raw_path)
    mixed = mix_ssl_with_official(sd, args.pretrained, args.interp_alpha, n_patches_out=n_patches_out)
    mix_path = out_dir / f"encoder_m2f_interp_a{args.interp_alpha}.pth"
    torch.save(mixed, mix_path)
    if is_main():
        print(f"saved {raw_path} and {mix_path} pos={tuple(sd['pos_embed'].shape)}")


def main():
    args = parse_args()
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(args.seed + dist.get_rank())
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    img_size = args.img_size
    crop_lo, crop_hi = float(args.crop_scale[0]), float(args.crop_scale[1])
    transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(crop_lo, crop_hi), interpolation=3),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    train_root = os.path.join(args.data_path, "train")
    dataset = datasets.ImageFolder(train_root, transform=transform)
    sampler = DistributedSampler(dataset, shuffle=True)
    loader = DataLoader(
        dataset,
        sampler=sampler,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    world = dist.get_world_size()
    eff_bs = args.batch_size * world * args.accum
    lr = args.blr * eff_bs / 256
    n_patches = (img_size // 14) ** 2
    if is_main():
        print(
            json.dumps(
                {
                    "images": len(dataset),
                    "world": world,
                    "img_size": img_size,
                    "batch_per_gpu": args.batch_size,
                    "accum": args.accum,
                    "eff_bs": eff_bs,
                    "lr": lr,
                    "steps_per_epoch": max(len(loader) // max(args.accum, 1), 1),
                    "epochs": args.epochs,
                    "n_last": 0 if args.lora else args.unfreeze_last_blocks,
                    "lora": args.lora,
                    "lora_last": args.lora_last_blocks if args.lora else 0,
                    "mask_ratio": args.mask_ratio,
                    "crop_scale": [crop_lo, crop_hi],
                    "grad_checkpoint": args.grad_checkpoint,
                }
            ),
            flush=True,
        )

    model = MAEDinoViTL14(
        img_size=img_size,
        decoder_depth=args.decoder_depth,
        norm_pix_loss=True,
        grad_checkpoint=args.grad_checkpoint,
    ).to(device)
    load_dino_encoder(model, args.pretrained, n_patches)
    if args.lora:
        n_bb = model.freeze_early_encoder(n_last=0, freeze_norm=True)
        n_lora = attach_qv_lora(
            model.encoder, last_n=args.lora_last_blocks, rank=args.lora_rank, alpha=args.lora_alpha
        )
        if is_main():
            print(json.dumps({"encoder_trainable": n_bb, "lora_params": n_lora, "norm_frozen": True}), flush=True)
    else:
        n_bb = model.freeze_early_encoder(n_last=args.unfreeze_last_blocks, freeze_norm=False)
        if is_main():
            print(json.dumps({"encoder_trainable": n_bb}), flush=True)
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=bool(args.lora))
    optimizer = torch.optim.AdamW(
        param_groups_weight_decay(
            model.module,
            args.weight_decay,
            lr,
            lora_lr_mult=args.lora_lr_mult,
            decoder_lr_mult=args.decoder_lr_mult,
            lora=bool(args.lora),
        ),
        lr=lr,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda")
    log_path = Path(args.output_dir) / "log.txt"
    t0 = time.time()
    global_step = 0
    accum = max(args.accum, 1)
    decoder_frozen = False
    for epoch in range(args.epochs):
        if args.lora and args.decoder_freeze_after > 0 and epoch == args.decoder_freeze_after and not decoder_frozen:
            n_fr = freeze_non_lora(model)
            decoder_frozen = True
            if is_main():
                print(json.dumps({"freeze_decoder_epoch": epoch, "n_params": n_fr}), flush=True)
        sampler.set_epoch(epoch)
        cur_lr = cosine_lr(optimizer, epoch, args.epochs, args.warmup_epochs)
        model.train()
        running = 0.0
        n = 0
        optimizer.zero_grad(set_to_none=True)
        micro = 0
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                loss, _, _ = model(images, mask_ratio=args.mask_ratio)
                loss = loss / accum
            scaler.scale(loss).backward()
            micro += 1
            running += loss.item() * accum
            n += 1
            if micro % accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if args.max_steps > 0 and global_step >= args.max_steps:
                    break
        if micro % accum != 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
        avg = running / max(n, 1)
        if is_main():
            stats = {"epoch": epoch, "loss": avg, "lr": cur_lr, "seconds": time.time() - t0, "step": global_step}
            print(json.dumps(stats), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(stats) + "\n")
            if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
                export_encoder(model, args)
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    if is_main():
        export_encoder(model, args)
        Path(args.output_dir).joinpath(".done").write_text("ok\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
