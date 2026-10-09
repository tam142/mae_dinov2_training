"""Load official ViT-L/14 into a chunked DINOv2 student; export teacher for M2F."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F


def interpolate_pos_embed(pos_embed: torch.Tensor, n_patches: int) -> torch.Tensor:
    cls, pat = pos_embed[:, :1], pos_embed[:, 1:]
    gs = int(pat.shape[1] ** 0.5)
    if gs * gs != pat.shape[1]:
        raise ValueError(f"pos_embed patches {pat.shape[1]} not square")
    dim = pat.shape[-1]
    new = int(n_patches ** 0.5)
    pat = pat.reshape(1, gs, gs, dim).permute(0, 3, 1, 2)
    pat = F.interpolate(pat, size=(new, new), mode="bicubic", align_corners=False)
    pat = pat.permute(0, 2, 3, 1).reshape(1, new * new, dim)
    return torch.cat([cls, pat], dim=1)


def unchunked_to_chunked(sd: dict, depth: int = 24, n_chunks: int = 4) -> dict:
    chunksize = depth // n_chunks
    out = {}
    for k, v in sd.items():
        if k.startswith("blocks."):
            idx_s, rest = k[len("blocks.") :].split(".", 1)
            idx = int(idx_s)
            chunk = idx // chunksize
            out[f"blocks.{chunk}.{idx}.{rest}"] = v
        else:
            out[k] = v
    return out


def chunked_to_unchunked(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        nk = k[len("module.") :] if k.startswith("module.") else k
        if nk.startswith("backbone."):
            nk = nk[len("backbone.") :]
        if nk.startswith("blocks."):
            parts = nk.split(".")
            # blocks.{chunk}.{block_idx}.{rest}  — skip Identity pads by using block_idx
            if len(parts) >= 4 and parts[1].isdigit() and parts[2].isdigit():
                nk = "blocks." + parts[2] + "." + ".".join(parts[3:])
        out[nk] = v
    return out


def remap_ls_for_adapter(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        nk = k.replace("ls1.gamma", "gamma1").replace("ls2.gamma", "gamma2")
        out[nk] = v
    return out


def _load_official_flat(path: str, n_patches: int) -> dict:
    raw = torch.load(path, map_location="cpu")
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        raw = raw["model"]
    raw = {k.replace("module.", "").replace("backbone.", ""): v for k, v in raw.items()}
    if "pos_embed" in raw and raw["pos_embed"].shape[1] != n_patches + 1:
        raw["pos_embed"] = interpolate_pos_embed(raw["pos_embed"], n_patches)
    return raw


def load_official_into_backbone(backbone, path: str, n_patches: int, n_chunks: int = 4) -> None:
    raw = _load_official_flat(path, n_patches)
    chunked = unchunked_to_chunked(raw, n_chunks=n_chunks)
    missing, unexpected = backbone.load_state_dict(chunked, strict=False)
    miss = [m for m in missing if "dino_head" not in m]
    print(f"loaded {path} n_chunks={n_chunks}")
    print(f"  missing: {miss[:12]}{'...' if len(miss) > 12 else ''} n={len(miss)}")
    print(f"  unexpected: {list(unexpected)[:12]} n={len(unexpected)}")


def teacher_to_m2f(sd: dict, n_patches_out: int = 37 * 37) -> dict:
    """Unchunk + restore 518-scale pos_embed (37^2 patches) for ViT-Adapter."""
    flat = chunked_to_unchunked(sd)
    if "pos_embed" in flat:
        n_now = flat["pos_embed"].shape[1] - 1
        if n_now != n_patches_out:
            flat["pos_embed"] = interpolate_pos_embed(flat["pos_embed"], n_patches_out)
    return remap_ls_for_adapter(flat)


def mix_ssl_with_official(ssl_adapter_sd: dict, official_path: str, alpha: float, n_patches_out: int = 37 * 37) -> dict:
    """θ = α θ_ssl + (1-α) θ_official in ViT-Adapter key space."""
    official = remap_ls_for_adapter(_load_official_flat(official_path, n_patches_out))
    out = {}
    n_mix = 0
    for k, v in ssl_adapter_sd.items():
        ov = official.get(k)
        if ov is not None and tuple(ov.shape) == tuple(v.shape):
            out[k] = alpha * v + (1.0 - alpha) * ov.to(dtype=v.dtype)
            n_mix += 1
        else:
            out[k] = v
    print(f"interpolated alpha={alpha} mixed={n_mix}/{len(ssl_adapter_sd)}")
    return out
