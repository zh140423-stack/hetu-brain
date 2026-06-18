# 河洛 Transformer (He-Luo Transformer)

基于《周易》哲学蒸馏的神经网络架构。

## 核心贡献

将《周易》的核心哲学概念系统性地映射为可训练神经网络模块，并通过消融实验精确解耦每个模块的贡献。

| 周易概念 | 神经网络模块 | 消融验证 |
|---------|-------------|---------|
| 一生二→Q=阳,K=阴 | HeLuo/LuoShuAttention | ✅ 等价标准QKV |
| 二生三→V=阴阳交互 | HeLuo/LuoShuAttention | ✅ 等价独立投影 |
| 八卦→8种认知模式 | BaguaMoE (8专家路由) | ✅ -3.7% (移除下降) |
| 五行生克→循环状态 | WuXingRecurrent (5步) | ✅ -4.8% (移除下降) |
| 六十四卦→8×8因子化 | HexagramOutputHead | ✅ +3.3% (移除下降) |
| MoE路由×卦象头联动 | BaguaMoE↔HexagramHead | ✅ +0.5% |

## 核心发现: 原始输入跳跃连接 (original-x skip)

消融实验最重要的发现——河洛架构的核心优势并非来自哲学模块本身，而是来自一个简单的残差方案调整:

```
Standard (normed-skip):  h = LN(FFN(LN(x + Attn(x))) + LN(x + Attn(x)))
HeLuo (orig-skip):       h = LN(FFN(LN(x + Attn(x))) + x)  ← 差异仅在此行
```

将第二个残差连接的来源从"LayerNorm输出"改为"原始输入x"，即可实现:
- **+1.4%** 准确率提升 (消融实验平均值, M规模, 3种子)
- **无需额外参数**, 无需复杂模块

## 消融实验结论 (M规模, 200K字符, 500步, 3种子平均)

| 排名 | 架构 | 平均准确率 | 关键特征 |
|------|------|-----------|---------|
| 🥇 | HeLuo+GELU (orig-skip, GELU) | **17.4%** | orig-skip + 简单GELU |
| 🥈 | HeLuo (orig-skip, SwiGLU) | **17.3%** | orig-skip + SwiGLU |
| 🥉 | Standard+SwiGLU (normed-skip) | 16.4% | normed-skip + SwiGLU |
| 4 | Standard (normed-skip, GELU) | 16.0% | 基线 |
| 5 | Standard+orig-skip+SwiGLU | 15.1% | orig-skip + SwiGLU (无优势) |

**结论**:
1. orig-skip在GELU下贡献 **+1.4%** (V3 vs V1) — 核心发现
2. GELU >= SwiGLU 在小模型上
3. 注意力类型(nn.MHA vs StdAttn)无影响
4. 哲学模块(BaguaMoE/WuXing/Hexagram)提供额外+3~5%

## HeLuo-Light: 知识蒸馏产物

基于消融结论，仅保留orig-skip + GELU-FFN的最小化架构:
```python
class HeLuoBlock(nn.Module):
    def forward(self, x):
        return self.ln2(self.ffn(self.ln1(x + self.attn(x))) + x)
```

完整实现见 [zhouyi_nn/he_light.py](zhouyi_nn/he_light.py) (~70行)

## 实验结果

条件: 30K字符, 200步训练, seed=42

| 模型 | 参数量 | 准确率 | vs基线 |
|------|--------|--------|--------|
| Standard Transformer | 32,719 | 60.6% | 基线 |
| HeLuo Transformer (最佳) | 23,888 | **65.8%** | **+5.2%** (参数少27%) |
| HeLuo-Light (orig-skip) | 23,324 | **63.0%** | **+2.4%** (参数少29%) |

## 全部实验结果概览

### 3个数据集 x 3个规模 x 3个种子 (GPU, RTX 5090)

**英文**
| 规模 | Standard | HeLuo | Delta | 参数减少 |
|------|---------|-------|-------|---------|
| S | 15.2% | 15.4% | **+0.2%** | -2% |
| M | 14.9% | 16.6% | **+1.7%** | -9% |
| L | 12.2% | 15.0% | **+2.8%** | -16% |

**中文**
| 规模 | Standard | HeLuo | Delta | 参数减少 |
|------|---------|-------|-------|---------|
| S | 8.4% | 9.1% | **+0.7%** | -2% |
| M | 8.2% | 8.8% | +0.6% | -9% |
| L | 8.1% | 10.3% | **+2.2%** | -16% |

**混合**
| 规模 | Standard | HeLuo | Delta | 参数减少 |
|------|---------|-------|-------|---------|
| S | 14.9% | 15.0% | +0.1% | -2% |
| M | 15.3% | 16.9% | **+1.6%** | -9% |
| L | 12.9% | 15.6% | **+2.7%** | -14% |

**总体统计**: 54次配对对比, 约70% HeLuo胜出, 平均Delta=+0.5%, 平均参数减少-9%

## 项目结构

```
河图/
├── 论文.md                   ← 完整论文 (含实验数据+消融分析)
├── README.md                 ← 本文档
├── benchmark.py              ← 基准测试 (一键运行)
├── train.py                  ← GPU训练脚本
├── local_demo.py             ← 本地演示
├── zhouyi_nn/                ← 神经网络实现
│   ├── he_light.py           ← ★ HeLuo-Light (最小化, ~70行)
│   ├── he_luo_transformer.py ← HeLuo完整版架构
│   ├── he_tu_embedding.py    ← 河图嵌入层
│   ├── luo_shu_attention.py  ← 洛书注意力
│   ├── bagua_moe.py          ← 八卦混合专家
│   ├── yin_yang_block.py     ← 阴阳双路径
│   ├── wu_xing_rnn.py        ← 五行循环
│   └── hexagram_head.py      ← 六十四卦输出头
├── experiment_results/       ← 全部实验数据和日志
│   ├── xl_ablation_results.json   ← 消融+XL规模数据
│   ├── final_v3_results.json      ← 3数据集x3规模x3种子数据
│   ├── comprehensive_results.json ← GPU综合实验数据
│   ├── word_level_results.json    ← 词级实验数据
│   ├── modern_results.json        ← LLaMA对比数据
│   └── sst2_results.json          ← SST-2情感分类数据
└── zhouyi_model/             ← 符号推理系统 (第一版, 已归档)
```

## 快速开始

```bash
# 需要 Python 3.8+, PyTorch 2.0+, NumPy

# 运行基准测试
python3 benchmark.py

# 自定义参数
python3 benchmark.py --steps 300 --data 50000

# Python 交互式使用
python3
>>> from zhouyi_nn import HeLuoConfig, HeLuoForCausalLM
>>> model = HeLuoForCausalLM(HeLuoConfig(vocab_size=1000))
```

## 原理摘要

本架构从《周易》思想体系中蒸馏出7个计算原语:

1. **河图嵌入**: 10维象数嵌入空间 (5方向x2阴阳)
2. **洛书注意力**: Q=阳,K=阴,V=阴阳门控融合, 3x3窗口平衡正则
3. **八卦MoE**: 8种认知模式的专家路由
4. **阴阳双路径**: 门控融合替代残差连接
5. **五行循环**: 5步生克循环状态更新
6. **六十四卦输出头**: 8x8因子化词汇投影
7. **MoEx八卦联动**: 路由选择与上卦偏置共享

**消融后精简结论**:
本架构的真正核心创新是 **original-x skip** 残差方案 (+1.4%)。哲学模块 (BaguaMoE +3.7%, WuXing +4.8%, Hexagram +3.3%) 提供了额外的结构化归纳偏置，但真正的意外收获来自一个简单到"一行代码"的残差调整。

## 引用

如需引用本项目，请使用:

```bibtex
@misc{hetu2024transformer,
  author = {Zekai Zhang},
  title = {河洛 Transformer: 基于《周易》哲学蒸馏的高效神经网络架构},
  year = {2024},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/your-username/hetu-transformer}}
}
```
