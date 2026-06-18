#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
河洛Transformer — GPU训练脚本

用法:
  本地CPU:    python3 train.py --steps 200 --data 30000
  GPU云主机:  python3 train.py --steps 2000 --data 500000 --batch 64
  MPS(Mac):   python3 train.py --device mps

输出:
  ./checkpoints/       ← 模型保存
  ./logs/              ← 训练日志
"""

import torch, sys, math, time, os, json, argparse
sys.path.insert(0, '.')
from zhouyi_nn import HeLuoConfig, HeLuoForCausalLM
from zhouyi_nn.hexagram_head import HexagramOutputHead
import torch.nn as nn, torch.nn.functional as F

# ===== 设备 =====
def get_device(device_str=None):
    if device_str: return torch.device(device_str)
    if torch.cuda.is_available(): return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

# ===== 标准基线 =====
class StandardTransformer(nn.Module):
    def __init__(self, V, d=32, nl=2, nh=4, df=128):
        super().__init__()
        self.emb = nn.Embedding(V, d); self.pos = nn.Parameter(torch.randn(1,64,d)*0.02)
        self.ln = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, nh, df, dropout=0.0, activation='gelu', batch_first=True)
        self.enc = nn.TransformerEncoder(layer, nl); self.ln2 = nn.LayerNorm(d); self.head = nn.Linear(d, V)
    def forward(self, x, labels=None):
        B, L = x.shape; h = self.emb(x) + self.pos[:,:L]; h = self.ln(h)
        mask = torch.triu(torch.full((L, L), float('-inf')), diagonal=1).to(x.device)
        h = self.enc(h, mask=mask); h = self.ln2(h)
        logits = self.head(h)
        loss = F.cross_entropy(logits[:,:-1].reshape(-1,logits.size(-1)), labels[:,1:].reshape(-1)) if labels is not None else None
        return {"loss": loss, "logits": logits}

class StdQKV(nn.Module):
    def __init__(self, d=16, h=2):
        super().__init__(); dh = d//h
        self.q = nn.Linear(d,d,bias=False); self.k = nn.Linear(d,d,bias=False)
        self.v = nn.Linear(d,d,bias=False); self.o = nn.Linear(d,d,bias=False)
        self.nh, self.dh = h, dh
    def forward(self, x, mask=None):
        B, L, D = x.shape; H, dh = self.nh, self.dh
        q = self.q(x).view(B, L, H, dh).transpose(1, 2)
        k = self.k(x).view(B, L, H, dh).transpose(1, 2)
        v = self.v(x).view(B, L, H, dh).transpose(1, 2)
        a = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(dh), dim=-1)
        return self.o((a @ v).transpose(1, 2).contiguous().view(B, L, -1))

def build_heluo(V, h=16, nl=1, nh=2, ff=32):
    cfg = HeLuoConfig(vocab_size=V, hidden_size=h, num_hidden_layers=nl,
        num_attention_heads=nh, intermediate_size=ff, max_position_embeddings=64, dropout=0.0)
    m = HeLuoForCausalLM(cfg)
    for ly in m.transformer.layers:
        ly.luo_shu_attn = StdQKV(h, nh)
        ly.yin_yang = nn.Identity()
    m.lm_head = HexagramOutputHead(cfg)
    return m

def build_standard(V, d=32, nl=2, nh=4, df=128):
    return StandardTransformer(V, d, nl, nh, df)

# ===== 数据 =====
def load_data(path, max_chars=30000):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()[:max_chars]
    chars = sorted(set(text))
    c2i = {c:i for i,c in enumerate(chars)}
    data = torch.tensor([c2i[c] for c in text])
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars)

# ===== 训练 =====
def train(model, td, vd, steps, batch=16, seq=48, lr=0.001, device='cpu', log_every=100):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    t0 = time.time()
    
    for s in range(steps):
        ix = torch.randint(len(td) - seq, (batch,))
        x = torch.stack([td[i:i+seq] for i in ix]).to(device)
        y = torch.stack([td[i+1:i+seq+1] for i in ix]).to(device)
        
        opt.zero_grad()
        loss = model(x, labels=y)['loss']
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        
        if (s+1) % log_every == 0:
            model.eval()
            with torch.no_grad():
                vix = torch.randint(len(vd) - seq, (batch,))
                vx = torch.stack([vd[i:i+seq] for i in vix]).to(device)
                vy = torch.stack([vd[i+1:i+seq+1] for i in vix]).to(device)
                vout = model(vx, labels=vy)
                vacc = (vout['logits'].argmax(-1) == vy).float().mean().item() * 100
                dt = time.time() - t0
                step_s = dt / (s+1)
                print(f"  step {s+1:>5}/{steps} | loss={loss.item():.4f} val_loss={vout['loss'].item():.4f} "
                      f"acc={vacc:.1f}% | {step_s:.3f}s/step")
            model.train()
    
    model.eval()
    with torch.no_grad():
        vix = torch.randint(len(vd) - seq, (min(batch*2, 32),))
        vx = torch.stack([vd[i:i+seq] for i in vix]).to(device)
        vy = torch.stack([vd[i+1:i+seq+1] for i in vix]).to(device)
        vout = model(vx, labels=vy)
        acc = (vout['logits'].argmax(-1) == vy).float().mean().item() * 100
    return {'loss': vout['loss'].item(), 'ppl': math.exp(vout['loss'].item()), 'acc': acc,
            'params': sum(p.numel() for p in model.parameters()), 'time': time.time() - t0,
            'steps': steps, 'device': str(device)}

# ===== 主函数 =====
def main():
    parser = argparse.ArgumentParser(description="河洛 Transformer 训练")
    parser.add_argument('--steps', type=int, default=200, help='训练步数')
    parser.add_argument('--data', type=int, default=30000, help='数据量(字符)')
    parser.add_argument('--batch', type=int, default=16, help='batch size')
    parser.add_argument('--seq', type=int, default=48, help='序列长度')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--device', type=str, default=None, help='设备(cuda/mps/cpu)')
    parser.add_argument('--model', choices=['standard', 'heluo'], default='heluo')
    parser.add_argument('--hidden', type=int, default=16, help='HeLuo hidden size')
    parser.add_argument('--layers', type=int, default=1, help='层数')
    parser.add_argument('--heads', type=int, default=2, help='注意力头数')
    parser.add_argument('--ff', type=int, default=32, help='MoE intermediate size')
    parser.add_argument('--dmodel', type=int, default=32, help='Standard d_model')
    parser.add_argument('--dff', type=int, default=128, help='Standard d_ff')
    parser.add_argument('--data-path', type=str, default='/tmp/pride_and_prejudice.txt', help='数据路径')
    parser.add_argument('--save', type=str, default=None, help='保存路径')
    args = parser.parse_args()
    
    device = get_device(args.device)
    print(f"\n  设备: {device}")
    
    td, vd, V = load_data(args.data_path, args.data)
    print(f"  数据: {len(td):,}训练 {len(vd):,}验证 | 词表: {V}")
    
    if args.model == 'heluo':
        model = build_heluo(V, args.hidden, args.layers, args.heads, args.ff)
    else:
        model = build_standard(V, args.dmodel, args.layers, args.heads, args.dff)
    
    p = sum(p.numel() for p in model.parameters())
    print(f"  模型: {args.model} | 参数: {p:,}")
    print()
    
    result = train(model, td, vd, args.steps, args.batch, args.seq, args.lr, device)
    
    print(f"\n  {'='*50}")
    print(f"  结果")
    print(f"  {'='*50}")
    print(f"  模型: {args.model} ({result['params']:,}参数)")
    print(f"  准确率: {result['acc']:.1f}%")
    print(f"  损失: {result['loss']:.4f}")
    print(f"  困惑度: {result['ppl']:.1f}")
    print(f"  训练时间: {result['time']:.0f}s ({args.steps}步)")
    
    if args.save:
        os.makedirs(os.path.dirname(args.save) or '.', exist_ok=True)
        torch.save(model.state_dict(), args.save)
        print(f"  已保存: {args.save}")
    
    print()

if __name__ == '__main__':
    main()
