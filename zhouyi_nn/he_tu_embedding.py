# -*- coding: utf-8 -*-
"""
河图嵌入层 (HeTu Embedding)

替代标准 Transformer 的 token embedding + 正弦波位置编码。

河图结构：
    南(7火)
       |
东(8木)—中(10土)—西(9金)
       |
    北(6水)

每个方向有一对阴阳数：
  北: 1(阳) + 6(阴) → 2维
  南: 2(阴) + 7(阳) → 2维
  东: 3(阳) + 8(阴) → 2维
  西: 4(阴) + 9(阳) → 2维
  中: 5(阳) + 10(阴) → 2维
  总计: 5×2 = 10维河图嵌入

每个 token 被映射到河图10维空间，
5个方向各携带阴阳两种属性。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class HeTuEmbedding(nn.Module):
    """
    河图嵌入层
    
    将 token 映射到 10 维河图空间 (5方向 × 2阴阳)，
    每个方向有固定数理权重。
    """
    
    # 河图先天数理权重 (每个方向的阳数/阴数)
    HE_TU_WEIGHTS = {
        "north": {"yang": 1.0, "yin": 6.0},    # 北=水
        "south": {"yang": 7.0, "yin": 2.0},    # 南=火
        "east":  {"yang": 3.0, "yin": 8.0},    # 东=木
        "west":  {"yang": 9.0, "yin": 4.0},    # 西=金
        "center":{"yang": 5.0, "yin": 10.0},   # 中=土
    }
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 标准 token 嵌入 → 再投影到河图空间
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.hidden_size
        )
        
        # 河图投影层: hidden_size → he_tu_dim (10维)
        self.he_tu_proj = nn.Linear(
            config.hidden_size, config.he_tu_dim, bias=False
        )
        
        # 河图逆投影层: he_tu_dim → hidden_size
        self.he_tu_inv_proj = nn.Linear(
            config.he_tu_dim, config.hidden_size, bias=False
        )
        
        # 注册河图数理权重 (不可训练)
        self.register_buffer(
            "he_tu_prior",
            torch.tensor([
                [1.0, 6.0],   # 北
                [7.0, 2.0],   # 南
                [3.0, 8.0],   # 东
                [9.0, 4.0],   # 西
                [5.0, 10.0],  # 中
            ], dtype=torch.float32)
        )
        
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        input_ids: (batch, seq_len)
        returns: (batch, seq_len, hidden_size)
        """
        B, L = input_ids.shape
        
        # 1. 标准 token 嵌入
        token_emb = self.token_embedding(input_ids)  # (B, L, D)
        
        # 2. 投影到河图10维空间
        he_tu_emb = self.he_tu_proj(token_emb)  # (B, L, 10)
        
        # 3. 河图数理先验注入：每个token的河图表示受数理权重影响
        he_tu_prior = self.he_tu_prior.view(1, 1, 5, 2)  # (1,1,5,2)
        he_tu_emb = he_tu_emb.view(B, L, 5, 2)
        he_tu_emb = he_tu_emb + 0.1 * he_tu_prior
        he_tu_emb = he_tu_emb.view(B, L, -1)
        
        # 4. 逆投影回隐藏维度
        output = self.he_tu_inv_proj(he_tu_emb)  # (B, L, D)
        
        return output


class HeTuPositionalEncoding(nn.Module):
    """
    河图位置编码 (替代正弦波)
    
    位置编码遵循河图数理:
    - 位置 pos 在方向 d 上的编码 = ∑(阴阳数 × 函数(pos, d))
    - 每个方向有独特的频率模式
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 河图各方向的基础频率
        direction_freqs = {
            "north":  1.0 / (10000 ** (0 / 5)),
            "south":  1.0 / (10000 ** (1 / 5)),
            "east":   1.0 / (10000 ** (2 / 5)),
            "west":   1.0 / (10000 ** (3 / 5)),
            "center": 1.0 / (10000 ** (4 / 5)),
        }
        
        # 每个方向产生 2 个编码 (yang + yin) = 10维
        # 再投影到 hidden_size
        pe = torch.zeros(config.max_position_embeddings, config.he_tu_dim)
        
        for pos in range(config.max_position_embeddings):
            idx = 0
            for dir_name, freq in direction_freqs.items():
                angle = pos * freq
                pe[pos, idx] = math.sin(angle)      # 阳
                pe[pos, idx + 1] = math.cos(angle)  # 阴
                idx += 2
        
        self.register_buffer('pe', pe)  # (max_len, 10)
        
        # 投影到 hidden_size
        self.pe_proj = nn.Linear(config.he_tu_dim, config.hidden_size, bias=False)
        
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        input_ids: (batch, seq_len)
        returns: (batch, seq_len, hidden_size)
        """
        B, L = input_ids.shape
        pe = self.pe[:L].unsqueeze(0).expand(B, -1, -1)  # (B, L, 10)
        pe = self.pe_proj(pe)  # (B, L, D)
        return pe
