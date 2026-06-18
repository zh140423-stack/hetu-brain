# -*- coding: utf-8 -*-
"""
六十四卦输出头 v2 (因子化版)

重新设计:

旧版问题:
  - 64个独立词汇投影, 参数量巨大 (14K vs 1K的Linear头)
  - 但是64倍于Linear头的参数却没有带来任何增益
  - 消融显示: 移除旧版后准确率反而提升 (66.4% vs 64.2%)

设计原理:
  六十四卦 = 8上卦 × 8下卦 的组合结构
  不是64个独立实体, 而是8上卦 + 8下卦的因子化组合

映射:
  上卦(天): 全局语境 → 影响整个输出分布
  下卦(地): 局部细节 → 调整具体token倾向
  
  卦象[i,j]的输出 = 基础投影 + 上卦_i的调偏 + 下卦_j的调偏
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HexagramOutputHead(nn.Module):
    """
    因子化六十四卦输出头
    
    参数量: V*dim + 8*V*2 + dim*8*2 = V*(dim+16) + 16*dim
    vs 旧版: ~8*(dim²+dim) + 6*dim + 64*V + 64 ≈ 10*dim² + 64*V
    
    对于 dim=16, V=79:
    新版: 79*32 + 256 = 2784  (vs 旧版 ~11000, vs Linear 1264)
    """
    
    def __init__(self, config):
        super().__init__()
        dim = config.hidden_size
        vocab_size = config.vocab_size
        
        # 共享基础投影 (三生万物中的"基础万物")
        self.base_proj = nn.Linear(dim, vocab_size, bias=False)
        
        # 8个上卦偏置 (代表8种"天"语境)
        # 每个上卦: 对词汇分布的整体调偏
        self.upper_bias = nn.Parameter(torch.zeros(8, vocab_size))
        
        # 8个下卦偏置 (代表8种"地"细节)
        # 每个下卦: 对词汇分布的局部调偏
        self.lower_bias = nn.Parameter(torch.zeros(8, vocab_size))
        
        # 门控网络: 每个位置选择激活哪些上卦/下卦
        # 输入 → 每个上卦的激活权重 + 每个下卦的激活权重
        self.upper_gate = nn.Linear(dim, 8, bias=False)
        self.lower_gate = nn.Linear(dim, 8, bias=False)
        
        # 初始化: 偏置和门控用小值
        nn.init.normal_(self.upper_bias, std=0.02)
        nn.init.normal_(self.lower_bias, std=0.02)
        
    def forward(self, hidden_states: torch.Tensor, moe_routing: torch.Tensor = None) -> torch.Tensor:
        """
        hidden_states: (batch, seq, dim)
        returns: (batch, seq, vocab_size)
        """
        B, L, D = hidden_states.shape
        
        # 基础投影: 每个token → 词汇分布
        base_logits = self.base_proj(hidden_states)  # (B,L,V)
        
        # ===== MoE路由联动 =====
        # 如果MoE提供了路由分布,用它作为上卦门控
        # 否则使用自己学习的门控
        if moe_routing is not None:
            upper_w = moe_routing  # (B,L,8), 已softmax, 直接使用
        else:
            upper_w = F.softplus(self.upper_gate(hidden_states))  # (B,L,8)
            upper_w = upper_w / (upper_w.sum(dim=-1, keepdim=True) + 1e-6) * 8
        
        # 下卦门控(仍然独立学习)
        lower_w = F.softplus(self.lower_gate(hidden_states))
        lower_w = F.softplus(self.lower_gate(hidden_states))  # (B,L,8)
        
        # 归一化: 让门控权重之和为8(保持量级)
        upper_w = upper_w / (upper_w.sum(dim=-1, keepdim=True) + 1e-6) * 8
        lower_w = lower_w / (lower_w.sum(dim=-1, keepdim=True) + 1e-6) * 8
        
        # 上卦偏置加权: (B,L,8) × (8,V) → (B,L,V)
        upper_contrib = upper_w.unsqueeze(-1) * self.upper_bias.unsqueeze(0).unsqueeze(0)
        upper_contrib = upper_contrib.sum(dim=2)  # (B,L,V)
        
        # 下卦偏置加权
        lower_contrib = lower_w.unsqueeze(-1) * self.lower_bias.unsqueeze(0).unsqueeze(0)
        lower_contrib = lower_contrib.sum(dim=2)  # (B,L,V)
        
        # 六十四卦输出 = 基础 + 上卦影响 + 下卦影响
        logits = base_logits + upper_contrib + lower_contrib
        
        return logits
