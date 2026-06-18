# -*- coding: utf-8 -*-
"""
河洛简化版 (HeLuo Light)

基于消融实验结论：核心优势来自 original-x skip 残差方案。
使用 GELU FFN（替代 SwiGLU），保留 orig-skip + StdAttn。

架构对比:
  Standard (Transformer): x → Attn → + → LN → FFN → + → LN
  HeLuo-Light (本文件):   x → Attn → + → LN → FFN → +orig-x → LN
                                                         ^关键差异
  第二步的残差来自原始输入 x，而不是 LN 后的值。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class StdAttn(nn.Module):
    """标准多头注意力 (与实验验证一致)"""
    def __init__(self, d, nh):
        super().__init__()
        assert d % nh == 0
        self.dh, self.nh = d // nh, nh
        self.qkv = nn.Linear(d, d * 3, bias=False)
        self.o = nn.Linear(d, d, bias=False)
    
    def forward(self, x):
        B, L, D = x.shape
        H, dh = self.nh, self.dh
        qkv = self.qkv(x).reshape(B, L, 3, H, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(dh), dim=-1)
        return self.o((attn @ v).transpose(1, 2).reshape(B, L, D))


class GELUFFN(nn.Module):
    """双线性 GELU FFN (替代 SwiGLU)"""
    def __init__(self, d, ff):
        super().__init__()
        self.fc1 = nn.Linear(d, ff)
        self.fc2 = nn.Linear(ff, d)
        self.act = nn.GELU()
    
    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class HeLuoBlock(nn.Module):
    """
    HeLuo 核心计算块
    
    关键: 第二步残差从原始 x 跳过 (original-x skip)
    Standard: h = LN(x + Attn(x)); out = LN(h + FFN(h))   ← 第二残差从 LN 输出
    HeLuo:    h = LN(x + Attn(x)); out = LN(FFN(h) + x)    ← 第二残差从原始 x  ← 核心优势
    """
    def __init__(self, d, nh, ff):
        super().__init__()
        self.attn = StdAttn(d, nh)
        self.ln1 = nn.LayerNorm(d)
        self.ffn = GELUFFN(d, ff)
        self.ln2 = nn.LayerNorm(d)
    
    def forward(self, x):
        return self.ln2(self.ffn(self.ln1(x + self.attn(x))) + x)


class HeLuoLight(nn.Module):
    """河洛简化版语言模型"""
    
    def __init__(self, vocab_size: int, d_model: int = 48, 
                 n_layers: int = 2, n_heads: int = 6, d_ff: int = 96,
                 max_seq_len: int = 1024):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_seq_len, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            HeLuoBlock(d_model, n_heads, d_ff) for _ in range(n_layers)
        ])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
    
    def forward(self, x, labels=None):
        B, L = x.shape
        h = self.emb(x) + self.pos[:, :L]
        for block in self.blocks:
            h = block(h)
        logits = self.head(self.ln(h))
        
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1)
            )
        return {"loss": loss, "logits": logits}
    
    @torch.no_grad()
    def generate(self, x, max_new=128, temperature=0.7):
        self.eval()
        for _ in range(max_new):
            out = self.forward(x)
            logits = out["logits"][:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, 1)
            x = torch.cat([x, next_tok], dim=-1)
        return x
