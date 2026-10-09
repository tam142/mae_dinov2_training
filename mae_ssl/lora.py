"""Q/V LoRA on DINOv2 Attention (ExPLoRA-style). Merged into qkv on export."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class QVLoRA(nn.Module):
    def __init__(self, dim: int, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.rank = rank
        self.scale = alpha / rank
        self.q_A = nn.Linear(dim, rank, bias=False)
        self.q_B = nn.Linear(rank, dim, bias=False)
        self.v_A = nn.Linear(dim, rank, bias=False)
        self.v_B = nn.Linear(rank, dim, bias=False)
        nn.init.kaiming_uniform_(self.q_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.q_B.weight)
        nn.init.kaiming_uniform_(self.v_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.v_B.weight)

    def delta_q(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_B(self.q_A(x)) * self.scale

    def delta_v(self, x: torch.Tensor) -> torch.Tensor:
        return self.v_B(self.v_A(x)) * self.scale


def _attn_forward_with_lora(attn: nn.Module, x: torch.Tensor) -> torch.Tensor:
    B, N, C = x.shape
    qkv = attn.qkv(x).reshape(B, N, 3, C)
    q, k, v = qkv.unbind(2)
    q = q + attn.qv_lora.delta_q(x)
    v = v + attn.qv_lora.delta_v(x)
    q = q.reshape(B, N, attn.num_heads, C // attn.num_heads)
    k = k.reshape(B, N, attn.num_heads, C // attn.num_heads)
    v = v.reshape(B, N, attn.num_heads, C // attn.num_heads)
    q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
    out = F.scaled_dot_product_attention(q, k, v, dropout_p=attn.attn_drop if attn.training else 0.0)
    out = out.transpose(1, 2).contiguous().view(B, N, C)
    return attn.proj_drop(attn.proj(out))


def attach_qv_lora(encoder: nn.Module, last_n: int = 4, rank: int = 16, alpha: float = 16.0) -> int:
    depth = len(encoder.blocks)
    n_params = 0
    for i, blk in enumerate(encoder.blocks):
        if i < depth - last_n:
            continue
        attn = blk.attn
        dim = attn.qkv.in_features
        attn.add_module("qv_lora", QVLoRA(dim, rank=rank, alpha=alpha).to(attn.qkv.weight.device, attn.qkv.weight.dtype))

        def _fwd(x, attn_bias=None, is_causal=False, _attn=attn):
            return _attn_forward_with_lora(_attn, x)

        attn.forward = _fwd
        n_params += sum(p.numel() for p in attn.qv_lora.parameters())
    return n_params


def merge_lora_into_state_dict(encoder: nn.Module) -> dict:
    sd = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
    for i, blk in enumerate(encoder.blocks):
        attn = blk.attn
        if not hasattr(attn, "qv_lora"):
            continue
        lora = attn.qv_lora
        key = f"blocks.{i}.attn.qkv.weight"
        C = attn.qkv.in_features
        w = sd[key]
        w[:C] = w[:C] + (lora.scale * (lora.q_B.weight @ lora.q_A.weight)).detach().cpu()
        w[2 * C :] = w[2 * C :] + (lora.scale * (lora.v_B.weight @ lora.v_A.weight)).detach().cpu()
        sd[key] = w
    drop = [k for k in sd if ".attn.qv_lora." in k]
    for k in drop:
        del sd[k]
    return sd
