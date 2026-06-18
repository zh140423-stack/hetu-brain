# -*- coding: utf-8 -*-
"""
河洛 Transformer (HeLuo Transformer)

基于《周易》哲学蒸馏的神经网络架构。
将河图、洛书、八卦、阴阳、五行、六十四卦映射为可训练的计算模块。

架构总览：
┌──────────────────────────────────────────────────┐
│              HeLuo Transformer                     │
├──────────────────────────────────────────────────┤
│  HeTuEmbedding   →  10维河图嵌入空间               │
│  × N Layers:                                      │
│    1. LuoShuAttention   ← 洛书幻方注意力机制       │
│    2. BaguaMoE          ← 八卦混合专家(8 experts)   │
│    3. YinYangBlock      ← 阴阳双路径处理           │
│    4. WuXingRecurrent   ← 五行循环状态更新          │
│  HexagramOutputHead → 64卦多视角输出层              │
└──────────────────────────────────────────────────┘

对比 Transformer:
  Transformer          |  HeLuo Transformer
  Attention            |  LuoShuAttention (幻方约束)
  MLP                  |  BaguaMoE (8专家路由)
  Residual             |  YinYangBlock (阴阳门控)
  Positional Encoding  |  HeTuEmbedding (象数编码)
  LM Head              |  HexagramHead (64头聚合)
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class HeLuoConfig:
    """河洛 Transformer 配置"""
    vocab_size: int = 50257
    hidden_size: int = 768           # 隐藏层维度
    num_hidden_layers: int = 12      # 层数
    num_attention_heads: int = 12    # 注意力头数
    intermediate_size: int = 3072    # FFN中间维度
    max_position_embeddings: int = 2048
    
    # 河洛特有参数
    he_tu_dim: int = 10              # 河图嵌入维度 (5方向×2阴阳)
    luo_shu_groups: int = 4          # 洛书变换组数
    num_bagua_experts: int = 8       # 八卦专家数
    top_k_experts: int = 2           # 每层激活的专家数
    wu_xing_steps: int = 5           # 五行循环步数
    
    layer_norm_eps: float = 1e-5
    dropout: float = 0.1
    use_he_tu_pe: bool = True        # 使用河图位置编码


class HeLuoTransformer(nn.Module):
    """河洛 Transformer 主干"""
    
    def __init__(self, config: HeLuoConfig):
        super().__init__()
        self.config = config
        
        from .he_tu_embedding import HeTuEmbedding, HeTuPositionalEncoding
        from .luo_shu_attention import LuoShuAttention
        from .bagua_moe import BaguaMoE
        from .yin_yang_block import YinYangBlock
        from .wu_xing_rnn import WuXingRecurrent
        
        # 河图嵌入层 (替换标准嵌入)
        self.embedding = HeTuEmbedding(config)
        if config.use_he_tu_pe:
            self.pos_encoding = HeTuPositionalEncoding(config)
        else:
            self.pos_encoding = None
        
        # 河洛层堆叠
        self.layers = nn.ModuleList([
            HeLuoLayer(config, layer_idx=i)
            for i in range(config.num_hidden_layers)
        ])
        
        self.ln_final = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)
        
    def forward(self, input_ids: torch.Tensor, 
                attention_mask: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 河图嵌入
        hidden_states = self.embedding(input_ids)
        
        # 河图位置编码 (非正弦波)
        if self.pos_encoding is not None:
            pos_emb = self.pos_encoding(input_ids)
            hidden_states = hidden_states + pos_emb
        
        hidden_states = self.dropout(hidden_states)
        
        # 通过各层
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
        
        hidden_states = self.ln_final(hidden_states)
        return hidden_states


class HeLuoLayer(nn.Module):
    """单层河洛计算块"""
    
    def __init__(self, config: HeLuoConfig, layer_idx: int):
        super().__init__()
        
        from .luo_shu_attention import LuoShuAttention
        from .bagua_moe import BaguaMoE
        from .yin_yang_block import YinYangBlock
        from .wu_xing_rnn import WuXingRecurrent
        
        # 1. 洛书注意力
        self.luo_shu_attn = LuoShuAttention(config)
        
        # 2. 八卦混合专家 (替代标准FFN)
        self.bagua_moe = BaguaMoE(config)
        
        # 3. 阴阳双路径处理 (替代残差连接)
        self.yin_yang = YinYangBlock(config)
        
        # 4. 五行循环状态更新
        self.wu_xing = WuXingRecurrent(config)
        
        self.ln1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.ln2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        
    def forward(self, hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, D = hidden_states.shape
        
        # 1. 洛书注意力 (带幻方约束)
        attn_out = self.luo_shu_attn(hidden_states, attention_mask)
        hidden_states = self.ln1(hidden_states + attn_out)
        
        # 2. 八卦混合专家 (自适应路由)
        moe_out = self.bagua_moe(hidden_states)
        hidden_states = self.ln2(hidden_states + moe_out)
        
        # 3. 阴阳双路径处理 (辩证融合)
        hidden_states = self.yin_yang(hidden_states)
        
        # 4. 五行循环状态更新
        hidden_states = self.wu_xing(hidden_states)
        
        return hidden_states


class HeLuoForCausalLM(nn.Module):
    """河洛 Transformer - 因果语言模型"""
    
    def __init__(self, config: HeLuoConfig):
        super().__init__()
        self.config = config
        self.transformer = HeLuoTransformer(config)
        
        from .hexagram_head import HexagramOutputHead
        self.lm_head = HexagramOutputHead(config)
        
        # 权重初始化
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)
    
    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None) -> dict:
        hidden = self.transformer(input_ids, attention_mask)
        # 收集八卦路由信息,传递给六十四卦头
        moe_routing = None
        if hasattr(self.transformer.layers[-1].bagua_moe, 'last_all_probs'):
            moe_routing = self.transformer.layers[-1].bagua_moe.last_all_probs
        
        # 调用lm_head(如果支持moe_routing参数则传递)
        if moe_routing is not None and hasattr(self.lm_head, 'forward') and 'moe_routing' in self.lm_head.forward.__code__.co_varnames:
            logits = self.lm_head(hidden, moe_routing=moe_routing)
        else:
            logits = self.lm_head(hidden)
        
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100
            )
            
            # 洛书幻方约束正则化损失
            magic_loss = self._collect_magic_loss()
            loss = loss + 0.01 * magic_loss
        
        return {"loss": loss, "logits": logits} if loss is not None else {"logits": logits}
    
    def _collect_magic_loss(self) -> torch.Tensor:
        """洛书幻方约束：每层洛书注意力矩阵的行列和应接近15"""
        magic = 0.0
        count = 0
        for layer in self.transformer.layers:
            if hasattr(getattr(layer.luo_shu_attn, "magic_loss", None), 'magic_loss'):
                w = layer.luo_shu_attn.magic_loss
                # 约束：对每个3×3窗口，行列和接近15
                B, H, W = w.shape
                for i in range(H):
                    if w is not None: magic += w
                    constraint_loss = constraint_loss + (row_sum - 15).pow(2).mean()
                for j in range(W):
                    col_sum = w[:, :, j].sum(dim=-2)
                    constraint_loss = constraint_loss + (col_sum - 15).pow(2).mean()
                count += 1
        return magic / max(count, 1) if count > 0 else torch.tensor(0.0)
    
    def generate(self, input_ids: torch.Tensor, 
                 max_new_tokens: int = 128,
                 temperature: float = 0.7,
                 do_sample: bool = True) -> torch.Tensor:
        """自回归生成"""
        self.eval()
        for _ in range(max_new_tokens):
            outputs = self.forward(input_ids)
            logits = outputs["logits"][:, -1, :]
            
            if do_sample:
                probs = F.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)
            
            input_ids = torch.cat([input_ids, next_token], dim=-1)
        return input_ids


def create_model(vocab_size: int = 50257) -> HeLuoForCausalLM:
    """创建河洛 Transformer 模型"""
    config = HeLuoConfig(vocab_size=vocab_size)
    return HeLuoForCausalLM(config)
