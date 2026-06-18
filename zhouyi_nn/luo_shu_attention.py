# -*- coding: utf-8 -*-
"""
河洛注意力 (最终版)

哲学基础:
  一生二 → Q=阳(Yang主动), K=阴(Yin被动)
  二生三 → V从阴阳交互产生 (非独立投影)  
  三生万物 → 从三元综合到完整输出
  一气化三清 → 元始(输入)→灵宝(注意力结构)→道德(输出)

洛书约束: 3×3窗口内注意力结构的平衡性正则

与标准注意力的区别:
  标准: Q=Wq·X, K=Wk·X, V=Wv·X (三个独立投影)
  河洛: Q=Yang·X, K=Yin·X, V=f(Q,K) (V从阴阳交互产生)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LuoShuAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        h = config.num_attention_heads
        dh = d // h
        self.num_heads = h
        self.head_dim = dh
        
        # 一→二: 阴阳分化
        self.yang_q = nn.Linear(d, d, bias=False)  # 阳 = Query
        self.yin_k = nn.Linear(d, d, bias=False)   # 阴 = Key
        
        # 二→三: V从阴阳门控产生
        self.yang_gate = nn.Linear(dh, dh, bias=False)
        self.yin_gate = nn.Linear(dh, dh, bias=False)
        self.v_mix = nn.Linear(dh * 2, dh, bias=False)
        
        # 三→万物: 输出投影
        self.out = nn.Linear(d, d, bias=False)
        
        self.magic_loss = torch.tensor(0.0)
    
    def forward(self, x, mask=None):
        B, L, D = x.shape
        H, dh = self.num_heads, self.head_dim
        
        # 一→二: Q=阳, K=阴
        q = self.yang_q(x).view(B, L, H, dh).transpose(1, 2)
        k = self.yin_k(x).view(B, L, H, dh).transpose(1, 2)
        
        # 二→三: QK交互产生注意力
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
        if mask is not None:
            attn = attn + mask.unsqueeze(1)
        attn_w = F.softmax(attn, dim=-1)
        
        # 三→V: 从阴阳门控产生V
        q_g = torch.sigmoid(self.yang_gate(q))
        k_g = torch.sigmoid(self.yin_gate(k))
        v_mixed = torch.cat([q_g * q, k_g * k], dim=-1)  # 阴阳融合
        v = self.v_mix(v_mixed)  # 融合→V
        
        # 三生万物: 注意力加权 + 输出
        out = attn_w @ v
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        out = self.out(out)
        
        # 洛书平衡约束
        if L >= 9:
            w = L // 3
            loss = torch.tensor(0.0, device=x.device)
            for i in range(w):
                for j in range(w):
                    block = attn_w[:, :, i*3:(i+1)*3, j*3:(j+1)*3]
                    loss = loss + (block.sum(-1) - block.sum(-1).mean(-1, keepdim=True)).pow(2).mean()
                    loss = loss + (block.sum(-2) - block.sum(-2).mean(-2, keepdim=True)).pow(2).mean()
            self.magic_loss = loss / (w * w * 2)
        else:
            self.magic_loss = torch.tensor(0.0, device=x.device)
        
        return out
