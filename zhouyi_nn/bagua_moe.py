# -*- coding: utf-8 -*-
"""
八卦混合专家模块 (Bagua Mixture of Experts)

替代标准 Transformer 的 FFN/MLP 层。

八卦 = 8种推理模式, 每种对应一个 expert:
  乾(天) = expert_0: 创造/综合
  兑(泽) = expert_1: 交流/表达
  离(火) = expert_2: 分析/明辨
  震(雷) = expert_3: 行动/突破
  巽(风) = expert_4: 渗透/适应
  坎(水) = expert_5: 深度/风险
  艮(山) = expert_6: 静止/专注
  坤(地) = expert_7: 包容/承载

每个 token 通过路由器选择 top-k 个专家。
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class BaguaRouter(nn.Module):
    """
    八卦路由器
    
    根据输入 token 的河图特征，选择最合适的八卦专家。
    每种八卦模式的激活受阴阳比和方向特征影响。
    """
    
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_bagua_experts
        self.top_k = config.top_k_experts
        
        # 路由网络
        self.router = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        
        # 八卦先验偏好 (每种八卦对不同token特征的偏好)
        self.register_buffer(
            "bagua_prior",
            torch.tensor([
                [0.9, 0.3, 0.4, 0.5, 0.6, 0.7, 0.1, 0.2],  # 权重前分布
            ])
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (batch, seq, dim)
        returns: routing_weights, selected_indices
        """
        B, L, D = x.shape
        
        # 路由logits
        router_logits = self.router(x)  # (B, L, 8)
        
        # top-k 选择
        top_k_logits, top_k_indices = torch.topk(
            router_logits, self.top_k, dim=-1
        )
        
        # softmax 归一化
        routing_weights = F.softmax(top_k_logits, dim=-1)
        
        # 存储完整路由分布 (给六十四卦头用)
        self.last_all_probs = F.softmax(router_logits, dim=-1)  # (B, L, 8)
        
        return routing_weights, top_k_indices


class BaguaExpert(nn.Module):
    """
    单个八卦专家
    每个专家对应一个八卦模式，有独特的激活函数和门控。
    """
    
    def __init__(self, config, expert_id: int, trigram_quality: str):
        super().__init__()
        self.expert_id = expert_id
        self.trigram_quality = trigram_quality
        
        hidden = config.intermediate_size
        dim = config.hidden_size
        
        # 每个 expert 有独立的 MLP
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        
        # 专家独特的门控偏置 (基于八卦品质)
        self.gate_bias = nn.Parameter(torch.zeros(hidden))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU 激活
        gate = F.silu(self.gate(x) + self.gate_bias)
        up = self.up(x)
        hidden = gate * up
        out = self.down(hidden)
        return out


class BaguaMoE(nn.Module):
    """
    八卦混合专家层
    
    8个专家(八卦)，每token激活top-k个。
    专家输出按路由权重加权融合。
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_experts = config.num_bagua_experts
        self.top_k = config.top_k_experts
        
        # 八卦品质描述
        trigram_qualities = [
            "creative", "communicative", "analytical", "action",
            "penetrative", "deep", "still", "receptive"
        ]
        
        # 8个专家
        self.experts = nn.ModuleList([
            BaguaExpert(config, i, trigram_qualities[i])
            for i in range(self.num_experts)
        ])
        
        self.router = BaguaRouter(config)
        
        # 专家间的共享连接 (八卦之间的生克关系)
        self.shared_gate = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        
        # 路由
        routing_weights, indices = self.router(x)  # (B,L,top_k), (B,L,top_k)
        
        # 暴露完整路由分布给上层使用
        self.last_all_probs = self.router.last_all_probs  # (B,L,8)
        
        # 初始化输出
        output = torch.zeros_like(x)
        
        # 对每个batch和序列位置，选top_k专家
        for b in range(B):
            for l in range(L):
                for k in range(self.top_k):
                    expert_id = indices[b, l, k]
                    weight = routing_weights[b, l, k]
                    expert_out = self.experts[expert_id](x[b: b+1, l: l+1])
                    output[b, l] += weight * expert_out.squeeze()
        
        # 共享连接 (八卦生克)
        shared = self.shared_gate(x)
        
        return output + 0.1 * shared
