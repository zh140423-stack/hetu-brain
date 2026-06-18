# -*- coding: utf-8 -*-
"""
阴阳双路径处理块 (YinYang Block)

替代标准 Transformer 的残差连接 + LayerNorm组合。

阴(坤)路径：接收、整合、保持 → 门控信号
阳(乾)路径：生成、变换、输出 → 激活信号

处理流程：
1. 输入分阴阳两路
2. 阳路：经过 FFN + GeLU (主动变换)
3. 阴路：经过门控整合 (被动保持)
4. 阴阳交融：阳出 × 阴门 + 阴出 × 阳门
5. 输出：辩证综合后的结果
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class YinYangBlock(nn.Module):
    """
    阴阳双路径处理
    
    对应周易："一阴一阳之谓道"
    阳 = 主动变换路径 (类似 transformer 的 FFN)
    阴 = 被动门控路径 (类似残差连接但带门控)
    """
    
    def __init__(self, config):
        super().__init__()
        dim = config.hidden_size
        hidden = config.intermediate_size
        
        # 阳路径：主动变换 (对应乾卦)
        self.yang_gate = nn.Linear(dim, hidden, bias=False)
        self.yang_up = nn.Linear(dim, hidden, bias=False)
        self.yang_down = nn.Linear(hidden, dim, bias=False)
        self.yang_norm = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        
        # 阴路径：门控保持 (对应坤卦)
        self.yin_gate = nn.Linear(dim, dim, bias=False)
        self.yin_norm = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        
        # 阴阳交融门
        self.blend_gate = nn.Linear(dim * 2, dim, bias=False)
        
        self.dropout = nn.Dropout(config.dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 阳路径：SwiGLU 变换
        yang = self.yang_norm(x)
        gate = F.silu(self.yang_gate(yang))
        up = self.yang_up(yang)
        yang_out = self.yang_down(gate * up)
        yang_out = self.dropout(yang_out)
        
        # 阴路径：门控残差
        yin = self.yin_norm(x)
        yin_gate = torch.sigmoid(self.yin_gate(yin))
        yin_out = yin * yin_gate
        
        # 阴阳交融
        blended = torch.cat([yang_out, yin_out], dim=-1)
        blend = torch.sigmoid(self.blend_gate(blended))
        
        # 输出 = 阳 × (1-阴门) + 阴 × 阳门
        output = yang_out * (1 - blend) + yin_out * blend
        
        return output
