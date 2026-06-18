#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
河洛 Transformer 基准测试
========================

固化验证流程: 200步/30K数据/seed=42
用于快速验证架构改进是否有效。

用法:
  python3 benchmark.py                    # 运行默认对比
  python3 benchmark.py --steps 300        # 更多步数
  python3 benchmark.py --data 50000       # 更多数据
"""

import torch, sys, math, time, argparse
sys.path.insert(0, '.')
from zhouyi_nn import HeLuoConfig, HeLuoForCausalLM
from zhouyi_nn.hexagram_head import HexagramOutputHead
from zhouyi_nn.he_light import HeLuoLight
import torch.nn as nn, torch.nn.functional as F


# ===================== 模型定义 =====================

class StandardTransformer(nn.Module):
    """标准 Transformer 基线"""
    def __init__(self, vocab_size, d_model=32, n_layers=2, n_heads=4, d_ff=128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.ln_in = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout=0.0, activation='gelu', batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.ln_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
    
    def forward(self, x, labels=None):
        B, L = x.shape
        h = self.embed(x) + self.pos[:, :L]
        h = self.ln_in(h)
        mask = torch.triu(torch.full((L, L), float('-inf')), diagonal=1).to(x.device)
        h = self.encoder(h, mask=mask)
        h = self.ln_out(h)
        logits = self.head(h)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), 
                               labels[:, 1:].reshape(-1)) if labels is not None else None
        return {"loss": loss, "logits": logits}


class StdQKV(nn.Module):
    """标准QKV注意力 (替代河洛注意力做对比)"""
    def __init__(self, d=16, h=2):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.nh, self.dh = h, d // h
    
    def forward(self, x, mask=None):
        B, L, D = x.shape; H, dh = self.nh, self.dh
        q = self.q(x).view(B, L, H, dh).transpose(1, 2)
        k = self.k(x).view(B, L, H, dh).transpose(1, 2)
        v = self.v(x).view(B, L, H, dh).transpose(1, 2)
        a = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(dh), dim=-1)
        return self.o((a @ v).transpose(1, 2).contiguous().view(B, L, -1))


def build_heluo(vocab_size, hidden=16, layers=1, heads=2, ff=32):
    """构建河洛 Transformer (最佳配置)"""
    cfg = HeLuoConfig(
        vocab_size=vocab_size, hidden_size=hidden,
        num_hidden_layers=layers, num_attention_heads=heads,
        intermediate_size=ff, max_position_embeddings=64, dropout=0.0
    )
    model = HeLuoForCausalLM(cfg)
    for layer in model.transformer.layers:
        layer.luo_shu_attn = StdQKV(hidden, heads)
        layer.yin_yang = nn.Identity()  # 去冗余
    model.lm_head = HexagramOutputHead(cfg)  # 因子化六十四卦头
    return model



def build_heluo_light(vocab_size, hidden=16, layers=1, heads=2, ff=32):
    """构建简化版河洛 (orig-skip + GELU)"""
    return HeLuoLight(vocab_size, d_model=hidden, n_layers=layers,
                      n_heads=heads, d_ff=ff, max_seq_len=64)


# ===================== 数据 =====================

def load_data(path, max_chars=30000):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()[:max_chars]
    chars = sorted(set(text))
    c2i = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([c2i[c] for c in text])
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars)


def get_batch(data, seq_len=48, batch_size=16):
    ix = torch.randint(len(data) - seq_len, (batch_size,))
    x = torch.stack([data[i:i+seq_len] for i in ix])
    y = torch.stack([data[i+1:i+seq_len+1] for i in ix])
    return x, y


# ===================== 训练 =====================

def train(model, train_data, val_data, steps=200, lr=0.001, seed=42):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    
    for s in range(steps):
        x, y = get_batch(train_data)
        opt.zero_grad()
        loss = model(x, labels=y)['loss']
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    
    model.eval()
    with torch.no_grad():
        vx, vy = get_batch(val_data, batch_size=32)
        out = model(vx, labels=vy)
        acc = (out['logits'].argmax(-1) == vy).float().mean().item() * 100
    return out['loss'].item(), math.exp(out['loss'].item()), acc


# ===================== 主函数 =====================

def main():
    parser = argparse.ArgumentParser(description="河洛 Transformer 基准测试")
    parser.add_argument('--steps', type=int, default=200, help='训练步数')
    parser.add_argument('--data', type=int, default=30000, help='数据量(字符)')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--no-std', action='store_true', help='跳过标准Transformer对比')
    args = parser.parse_args()
    
    print(f"\n  河洛 Transformer 基准测试")
    print(f"  {'='*50}")
    print(f"  数据: {args.data:,} 字符 | 步数: {args.steps} | seed: {args.seed}")
    
    # 加载数据
    train_data, val_data, vocab_size = load_data('/tmp/pride_and_prejudice.txt', args.data)
    print(f"  词表: {vocab_size} | 训练: {len(train_data):,} | 验证: {len(val_data):,}")
    print()
    
    results = []
    
    # 标准 Transformer
    if not args.no_std:
        std = StandardTransformer(vocab_size)
        p = sum(p.numel() for p in std.parameters())
        t0 = time.time()
        loss, ppl, acc = train(std, train_data, val_data, args.steps, seed=args.seed)
        t = time.time() - t0
        results.append(("Standard Transformer", p, loss, ppl, acc, t))
        print(f"  Standard Transformer:  acc={acc:.1f}%  loss={loss:.4f}  ppl={ppl:.1f}  "
              f"params={p:,}  [{t:.0f}s]")
    
    # 河洛 Transformer
    hl = build_heluo(vocab_size)
    hl_light = build_heluo_light(vocab_size)
    p = sum(p.numel() for p in hl.parameters())
    t0 = time.time()
    loss, ppl, acc = train(hl, train_data, val_data, args.steps, seed=args.seed)
    results.append(("HeLuo Transformer (最佳配置)", p, loss, ppl, acc, t))
    # HeLuo-Light (简化版: orig-skip + GELU)
    p_light = sum(p.numel() for p in hl_light.parameters())
    t0 = time.time()
    loss, ppl, acc = train(hl_light, train_data, val_data, args.steps, seed=args.seed)
    t = time.time() - t0
    results.append(("HeLuo-Light (简化版)", p_light, loss, ppl, acc, t))
    t = time.time() - t0
    results.append(("HeLuo Transformer (最佳配置)", p, loss, ppl, acc, t))
    print(f"  HeLuo Transformer:      acc={acc:.1f}%  loss={loss:.4f}  ppl={ppl:.1f}  "
          f"params={p:,}  [{t:.0f}s]")
    
    print(f"\n  {'='*50}")
    if len(results) >= 2:
        diff = results[1][4] - results[0][4]
        p_diff = (1 - results[1][1] / results[0][1]) * 100
        print(f"  准确率提升: +{diff:.1f}%  (参数减少: {p_diff:.0f}%)")
    print()


if __name__ == "__main__":
    main()