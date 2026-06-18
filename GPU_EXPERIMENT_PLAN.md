# 河洛 Transformer — GPU 实验计划

## 目标

验证河洛架构在百万参数+百万数据规模下是否保持参数效率优势。

## 当前已验证的基线

| 模型 | 参数 | 数据 | 准确率 |
|------|------|------|--------|
| HeLuo S | 24K | 30K | 63% |
| Standard | 32K | 30K | 54% |
| HeLuo L | 600K | 30K | 60% (过拟合) |
| BigStd | 500K | 30K | 54% (需更多步) |

## GPU上要验证的关键问题

**1. HeLuo的Scaling Law斜率是否比Standard陡？**
在同等参数下，HeLuo的优势能否随参数增长而保持或扩大？

**2. BaguaMoE在GPU上是否受益？**
当前CPU上MoE循环是Python for-loop（性能瓶颈），
GPU上可以向量化实现，预期速度提升100x以上，
使MoE真正发挥价值。

**3. 中文数据是否更适合？**
周易架构的归纳偏置在中文古籍/哲学文本上理论上更匹配。

## 推荐平台

- **AutoDL** (~3元/小时): RTX 4090, 24GB, 国内方便
- **Google Colab Pro** (~50元/月): T4/P100
- **Lambda Labs** (~$0.5/小时): A10G

## 快速启动

```bash
# 安装
pip install -r requirements.txt

# HeLuo训练 (GPU)
python3 train.py --device cuda --steps 2000 --data 500000 \
    --model heluo --hidden 64 --layers 4 --heads 4 --ff 128

# Standard对比 (GPU)  
python3 train.py --device cuda --steps 2000 --data 500000 \
    --model standard --dmodel 128 --layers 4 --heads 8 --dff 512

# 快速验证
python3 benchmark.py --steps 500 --data 100000
```

## 规模阶梯

| 级别 | 参数 | 配置 | GPU时间 |
|------|------|------|---------|
| S (已验证) | 24K | h=16,l=1,ff=32 | ~1秒 |
| M (已验证) | 160K | h=32,l=2,ff=64 | ~3秒 |
| L | 600K | h=48,l=3,ff=96 | ~10秒 |
| XL | 1.2M | h=64,l=4,ff=128 | ~30秒 |
| 2XL | 5M | h=128,l=6,ff=256 | ~2分钟 |
| 3XL | 20M | h=256,l=8,ff=512 | ~10分钟 |

## 保存/加载模型

```python
import torch
from train import build_heluo

model = build_heluo(vocab_size, hidden=64, layers=4, heads=4, ff=128)
# 训练后保存
torch.save(model.state_dict(), 'heluo_xl.pth')
# 加载
model.load_state_dict(torch.load('heluo_xl.pth'))
```
