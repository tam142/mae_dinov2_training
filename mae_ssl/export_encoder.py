#!/usr/bin/env python3
"""Save MAE encoder-only weights for ViT-Adapter / Mask2Former."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def unwrap(obj):
    if isinstance(obj, dict):
        if "model" in obj and isinstance(obj["model"], dict):
            return obj["model"]
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            return obj["state_dict"]
    return obj


def encoder_only(sd: dict) -> dict:
    skip = ("decoder", "mask_token")
    out = {}
    for k, v in sd.items():
        nk = k[len("module.") :] if k.startswith("module.") else k
        if any(s in nk for s in skip):
            continue
        out[nk] = v
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    args = p.parse_args()
    sd = encoder_only(unwrap(torch.load(args.src, map_location="cpu")))
    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(sd, args.dst)
    print(f"wrote {args.dst} ({len(sd)} encoder keys)")


if __name__ == "__main__":
    main()
