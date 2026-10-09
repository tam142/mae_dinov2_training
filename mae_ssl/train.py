#!/usr/bin/env python3
"""Continue MAE ViT-L/16 pretraining on canopy tiles (Facebook recipe)."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from models_mae import mae_vit_large_patch16


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", default="/workspace/mae_ssl_data")
    p.add_argument("--output-dir", default="/workspace/dinov2_eval_notebook/work_dirs/mae_ssl")
    p.add_argument(
        "--pretrained", default="/workspace/checkpoints/mae_pretrain_vit_large.pth"
    )
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--blr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def is_main():
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0


def param_groups_weight_decay(model, weight_decay):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 1 or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": no_decay, "weight_decay": 0.0},
        {"params": decay, "weight_decay": weight_decay},
    ]


def cosine_lr(optimizer, epoch, epochs, warmup, base_lr):
    if epoch < warmup:
        lr = base_lr * (epoch + 1) / max(warmup, 1)
    else:
        t = (epoch - warmup) / max(epochs - warmup, 1)
        lr = base_lr * 0.5 * (1.0 + math.cos(math.pi * t))
    for g in optimizer.param_groups:
        g["lr"] = lr
    return lr


def load_encoder(model, path):
    obj = torch.load(path, map_location="cpu")
    sd = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
    missing, unexpected = model.load_state_dict(sd, strict=False)
    miss = [k for k in missing if not k.startswith("decoder") and k != "mask_token"]
    if is_main():
        print(f"loaded encoder from {path}")
        print(f"  missing (non-decoder): {miss}")
        print(f"  unexpected: {unexpected}")


def save_ckpt(model, optimizer, epoch, args, name):
    path = Path(args.output_dir) / name
    sd = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
    torch.save(
        {"model": sd, "optimizer": optimizer.state_dict(), "epoch": epoch, "args": vars(args)},
        path,
    )
    if is_main():
        print(f"saved {path}")


def main():
    args = parse_args()
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(args.seed + dist.get_rank())

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.2, 1.0), interpolation=3),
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
    eff_bs = args.batch_size * world
    lr = args.blr * eff_bs / 256
    if is_main():
        print(f"images={len(dataset)} world={world} batch/gpu={args.batch_size} "
              f"eff_bs={eff_bs} lr={lr:.3e} steps/epoch={len(loader)}")

    model = mae_vit_large_patch16(norm_pix_loss=True).to(device)
    load_encoder(model, args.pretrained)
    model = DDP(model, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(
        param_groups_weight_decay(model.module, args.weight_decay),
        lr=lr,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda")

    log_path = Path(args.output_dir) / "log.txt"
    t0 = time.time()
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        cur_lr = cosine_lr(optimizer, epoch, args.epochs, args.warmup_epochs, lr)
        model.train()
        running = 0.0
        n = 0
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss, _, _ = model(images, mask_ratio=args.mask_ratio)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()
            n += 1
        avg = running / max(n, 1)
        if is_main():
            stats = {
                "epoch": epoch,
                "loss": avg,
                "lr": cur_lr,
                "seconds": time.time() - t0,
            }
            print(json.dumps(stats), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(stats) + "\n")
            if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
                save_ckpt(model, optimizer, epoch, args, f"checkpoint-{epoch:04d}.pth")

    if is_main():
        save_ckpt(model, optimizer, args.epochs - 1, args, "checkpoint-last.pth")
        Path(args.output_dir).joinpath(".done").write_text("ok\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
