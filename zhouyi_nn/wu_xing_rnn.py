# -*- coding: utf-8 -*-
"""
五行循环状态更新 (WuXing Recurrent)

替代 Transformer 的残差状态更新，改用五行生克循环。

五行相生(生成)：
  木→火→土→金→水→木
五行相克(约束)：
  木→土→水→火→金→木

计算流程：
1. 输入状态经过5步循环
2. 每步对应一个元素的变换：
   - 木(震巽): 生发扩张
   - 火(离): 明辨提炼
   - 土(坤艮): 承载整合
   - 金(乾兑): 收敛精炼
   - 水(坎): 深度反思
3. 相生 = 前馈变换
4. 相克 = 门控约束
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


ELEMENT_NAMES = ["wood", "fire", "earth", "metal", "water"]


class WuXingRecurrent(nn.Module):
    """
    五行循环状态更新
    
    输入 → 木 → 火 → 土 → 金 → 水 → 输出
    
    每个元素步包含：
    - 相生变换 (前馈)
    - 相克门控 (约束)
    """
    
    def __init__(self, config):
        super().__init__()
        dim = config.hidden_size
        self.steps = config.wu_xing_steps
        
        # 5个元素的变换层
        self.element_transforms = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim, bias=False),
                nn.LayerNorm(dim, eps=config.layer_norm_eps),
                nn.GELU(),
                nn.Linear(dim, dim, bias=False),
            )
            for _ in range(5)
        ])
        
        # 相克门控 (每个元素对另一个的约束)
        self.control_gates = nn.ModuleList([
            nn.Linear(dim, dim, bias=False)
            for _ in range(5)  # 木克土, 火克金, 土克水, 金克木, 水克火
        ])
        
        # 相生权重 (每个元素对其后一个的影响强度)
        self.generate_gates = nn.ModuleList([
            nn.Linear(dim, dim, bias=False)
            for _ in range(5)
        ])
        
        self.norm = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq, dim)
        经过5步五行循环后输出
        """
        state = x
        
        for step in range(self.steps * 2):  # 两轮循环
            elem_idx = step % 5
            
            # 相生: 当前元素影响下一个元素
            gen_gate = torch.sigmoid(
                self.generate_gates[elem_idx](state)
            )
            gen_out = self.element_transforms[elem_idx](state)
            
            # 相克: 当前元素约束被克元素
            controlled_idx = (elem_idx + 2) % 5  # 木克土, 火克金...
            con_gate = torch.sigmoid(
                self.control_gates[controlled_idx](state)
            )
            
            # 状态更新: 生 + 克
            state = state + gen_gate * gen_out * (1 - con_gate)
            state = self.norm(state)
        
        return state
