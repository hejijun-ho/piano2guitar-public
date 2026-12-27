"""Decoder-only Transformer policy (prefix = conditions + content [+ ctx], target = tab). RoPE, RMSNorm, SwiGLU, KV cache."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab: int = 700
    d_model: int = 768
    n_layer: int = 12
    n_head: int = 12
    d_ff: int = 2048
    max_len: int = 1024
    dropout: float = 0.1


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.w


def rope_cache(L, hd, device, base=10000.0):
    inv = 1.0 / base ** (torch.arange(0, hd, 2, device=device).float() / hd)
    t = torch.arange(L, device=device).float()
    f = torch.outer(t, inv)
    return f.cos(), f.sin()


def apply_rope(x, c, s):  # x: (B, H, T, hd); c, s: (B or 1, 1, T, hd/2)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2).to(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.h, self.hd = cfg.n_head, cfg.d_model // cfg.n_head
        self.n1, self.n2 = RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w12 = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.w3 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = cfg.dropout

    def forward(self, x, cos, sin, attn_mask=None, cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if cache.get("k") is not None:
                k = torch.cat([cache["k"], k], 2)
                v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        dp = self.drop if self.training else 0.0
        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=(cache is None or T > 1), dropout_p=dp)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        x = x + F.dropout(self.o(y.transpose(1, 2).reshape(B, T, D)), dp, self.training)
        a, b = self.w12(self.n2(x)).chunk(2, -1)
        return x + F.dropout(self.w3(F.silu(a) * b), dp, self.training)


class Arranger(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)
        self.head.weight = self.emb.weight
        self.apply(self._init)
        for b in self.blocks:
            nn.init.normal_(b.o.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))
            nn.init.normal_(b.w3.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))
        cos, sin = rope_cache(cfg.max_len, cfg.d_model // cfg.n_head, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, ids, caches=None, pos0: int = 0, attn_mask=None, positions=None, return_hidden: bool = False):
        x = self.emb(ids)
        T = ids.shape[1]
        if positions is None:
            cos, sin = self.cos[None, None, pos0:pos0 + T], self.sin[None, None, pos0:pos0 + T]
        else:  # per-sample positions for left-padded prompts: (B, T)
            cos, sin = self.cos[positions][:, None], self.sin[positions][:, None]
        for i, b in enumerate(self.blocks):
            x = b(x, cos, sin, attn_mask, None if caches is None else caches[i])
        h = self.norm(x)
        return (self.head(h), h) if return_hidden else self.head(h)
