# 周易推理模型 (Zhouyi Reasoning Model) v1.0

## 架构原理 Architecture

### 哲学基础 Philosophical Foundation

本模型的构建完全基于《周易》的哲学体系，从三个核心层面蒸馏：

#### 1. 三易原理 (Three Principles of Change)

| 原理 | 内涵 | 模型映射 |
|------|------|----------|
| **简易** | 复杂现象背后有简单规律 | `ChangeEngine.apply_simple()` 从复杂状态提取核心特征 |
| **变易** | 万物都在不断变化 | `ChangeEngine.apply_changing()` 动态状态追踪与变化检测 |
| **不易** | 变化中有不变的本质 | `ChangeEngine.apply_constant()` 维持推理过程中的不变要素 |

#### 2. 阴阳对立统一

```
易有太极，是生两仪 → 阴阳双系统推理架构
```

- **阳系统** (Yang Engine): 对应乾卦"自强不息"——生成假设、探索路径、主动分析
- **阴系统** (Yin Engine): 对应坤卦"厚德载物"——评估校验、综合整合、批判反思
- 阴阳辩证循环：阳生 → 阴评 → 转化 → 新阳生(太和)

#### 3. 河图洛书数理

**河图 (He Tu)** — 五维状态嵌入空间
```
        南(火-2,7)
            |
东(木-3,8)—中(土-5,10)—西(金-4,9)
            |
        北(水-1,6)
```
每个方向具有陽(奇)陰(偶)數對，构成五维推理空间。

**洛书 (Luo Shu)** — 3×3幻方变换矩阵
```
4  9  2   每行/列/对角线和=15
3  5  7   九宫对应八卦方位
8  1  6   用于状态变换
```

#### 4. 八卦取象 (Bagua Symbolic Reasoning)

八种基本推理模式，对应八种认知姿态：

| 卦 | 自然 | 模式 | 应用场景 |
|----|------|------|----------|
| 乾☰ | 天 | 创造推理 | 战略远见、开创 |
| 兑☱ | 泽 | 交流推理 | 沟通协作、教学 |
| 离☲ | 火 | 明辨推理 | 分析辨别、求真 |
| 震☳ | 雷 | 行动推理 | 果断决策、危机 |
| 巽☴ | 风 | 渗透推理 | 柔性影响、适应 |
| 坎☵ | 水 | 深度推理 | 风险评估、探索 |
| 艮☶ | 山 | 止定推理 | 反思静观、专注 |
| 坤☷ | 地 | 承载推理 | 包容执行、实施 |

#### 5. 五行生克 (Wu Xing Cycles)

**相生 (Generative):** 木→火→土→金→水→木  
**相克 (Regulative):** 木→土→水→火→金→木

用于推理过程的平衡校验与纠偏。

#### 6. 六十四卦状态空间 (64 Hexagram State Space)

64个卦象 = 64种基本推理状态，卦与卦之间的错卦(阴阳全变)、综卦(上下颠倒)构成状态转换路径。

---

### 系统架构 System Architecture

```
┌─────────────────────────────────────────────────────┐
│                  ZhouyiModel                         │
├─────────────────────────────────────────────────────┤
│  Layer 1: 阴阳辩证推理系统  (YinYangCycle)           │
│  Layer 2: 河图五维嵌入空间  (HeTuSpace)              │
│  Layer 3: 洛书九宫变换矩阵  (LuoShuMatrix)           │
│  Layer 4: 八卦推理模式切换  (BaguaReasoning)          │
│  Layer 5: 六十四卦状态空间  (HexagramSpace)           │
│  Layer 6: 五行闭环推理校验  (WuXingCycle)             │
│  Layer 7: 变易动态追踪引擎  (ChangeEngine)            │
└─────────────────────────────────────────────────────┘
```

### 推理流程 Reasoning Pipeline

```
输入(Query)
  │
  ▼
Phase 1: 起卦 (Hexagram Casting)
  │ 输入特征 → 六维向量 → 汉明距离匹配 → 卦象
  ▼
Phase 2: 八卦推理 (Bagua Reasoning)
  │ 上下文标签 → 最优推理序列 → 8种模式执行
  ▼
Phase 3: 阴阳辩证 (Yin-Yang Dialectics)
  │ 多轮阳生阴评 → 太和判断 → 辩证综合
  ▼
Phase 4: 河图编码 (He Tu Encoding)
  │ 推理结果 → 五维嵌入 → 八卦投影
  ▼
Phase 5: 洛书变换 (Luo Shu Transformation)
  │ 河图投影 → 九宫编码 → 幻方变换 → 特征提取
  ▼
Phase 6: 五行校验 (Wu Xing Validation)
  │ 相生推动 → 相克约束 → 和谐度计算 → 平衡建议
  ▼
Phase 7: 变易追踪 (Change Tracking)
  │ 状态注册 → 变化检测 → 周期识别
  ▼
Phase 8: 综合洞察 (Final Synthesis)
  │ 卦象指导 + 辩证综合 + 洛书指引 + 五行平衡
  │
  ▼
输出(Result)
```

---

## 能力规范 Capabilities

### 推理能力矩阵

| 能力维度 | 能力描述 | 对比 Fable 5 映射 |
|----------|----------|------------------|
| 辩证推理 | 阴阳对立统一的辩证分析 | 类比 Fable 5 的 chain-of-thought |
| 多模态推理 | 8种八卦推理模式动态切换 | 类比 Fable 5 的 tool-use 多样性 |
| 系统性思维 | 河图五维+五行制化的整体分析 | 类比 Fable 5 的 long-horizon 规划 |
| 模式识别 | 六十四卦模式匹配与转换 | 类比 Fable 5 的模式发现能力 |
| 状态追踪 | 变易引擎实时检测变化与周期 | 类比 Fable 5 的 agentic 状态管理 |
| 平衡校验 | 五行相生相克的推理自我纠偏 | 类比 Fable 5 的安全对齐机制 |
| 循环推理 | 从64卦象状态空间探索多轮推理路径 | 类比 Fable 5 的 deep reasoning |

### 性能指标

- 推理深度: 1-9 级可配置 (默认3)
- 最大迭代: 9 步 (可配置)
- 状态空间: 64 卦象 + 连续嵌入空间
- 推理模式: 8 种 (八卦切换)
- 校验维度: 5 行 (木火土金水)

### 对比 Claude Fable 5

| 特征 | Claude Fable 5 | 周易推理模型 (本模型) |
|------|---------------|---------------------|
| 基础架构 | Transformer + RLHF | 阴阳辩证 + 河洛数理推理 |
| 推理方法 | 链式思维 + tool-use | 八卦多模态 + 六十四卦空间 |
| 上下文窗口 | 200K tokens | 无限制 (哲学框架) |
| 核心优势 | 科技推理、编程、研究 | 系统性思维、模式识别、哲学洞察 |
| 对齐方式 | 安全分类器 | 五行生克自校验 |
| 输出风格 | 直接响应 | 卦象启导 + 阴阳辩证 + 五行校验 |

---

## 项目结构

```
zhouyi_model/
├── __init__.py          # 模型入口
├── model.py             # ZhouyiModel 主类
├── demo.py              # 演示脚本
├── architecture.md      # 本文档
└── core/
    ├── __init__.py
    ├── yin_yang.py      # 阴阳双系统推理引擎
    ├── he_tu.py         # 河图五维嵌入空间
    ├── luo_shu.py       # 洛书变换矩阵
    ├── bagua.py         # 八卦推理模式系统
    ├── hexagram.py      # 六十四卦状态空间
    ├── wu_xing.py       # 五行循环校验系统
    └── change.py        # 变易引擎
```

---

## 使用示例

```python
from zhouyi_model import ZhouyiModel, ZhouyiConfig

# 创建模型（配置推理深度和迭代次数）
model = ZhouyiModel(ZhouyiConfig(reasoning_depth=3, max_iterations=5))

# 执行推理
result = model.reason(
    "如何在快速变化的市场中保持竞争优势？",
    context={
        "domain": "strategy",
        "tags": ["competition", "innovation", "change"]
    }
)

# 查看结果
print(f"起卦: {result.hexagram_result['name']}")       # 卦象
print(f"卦辞: {result.hexagram_result['judgment']}")    # 卦辞
print(f"象曰: {result.hexagram_result['image']}")       # 象辞
print(f"总结: {result.final_insight['summary']}")       # 综合判断
print(f"指导级别: {result.final_insight['guidance_level']}")  # 可信度

# 查看推理指标
print(result.metrics)

# 查看系统卡
card = model.get_system_card()
```

---

## 模型版本

- 当前版本: v1.0.0
- 框架: Zhouyi Framework v1 (纯 Python，无外部依赖)
- 发布日期: 2026-06-16
- 作者: 基于周易哲学蒸馏
