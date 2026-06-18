#!/usr/bin/env python3
"""
训练 HeLuo-Light 神经嵌入引擎

原理:
  1. 收集项目文件中的中文+英文文本
  2. 训练 HeLuo-Light 做字符级 next-token prediction
  3. 语言模型训练后，隐藏层捕获语义模式
  4. 用隐藏层均值做 48 维嵌入向量
  5. 路由时比较查询嵌入与八卦原型嵌入的余弦相似度

输出:
  model/heluo_embedder.pth  — 训练好的模型权重
  model/heluo_vocab.json     — 字符词表
"""

import os, sys, json, math, time, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
import torch.nn.functional as F

from zhouyi_nn.he_light import HeLuoLight

# ==================== 数据采集 ====================

def collect_text() -> str:
    """从项目文件收集训练文本"""
    texts = []
    project_root = os.path.join(os.path.dirname(__file__), '..')
    
    # Python 文件
    for f in glob.glob(os.path.join(project_root, '**/*.py'), recursive=True):
        try:
            with open(f, 'r', encoding='utf-8', errors='ignore') as fp:
                texts.append(fp.read())
        except: pass
    
    # Markdown 文档
    for f in glob.glob(os.path.join(project_root, '**/*.md'), recursive=True):
        try:
            with open(f, 'r', encoding='utf-8', errors='ignore') as fp:
                texts.append(fp.read())
        except: pass
    
    # JSON 文件（路由描述、记忆）
    for f in glob.glob(os.path.join(project_root, 'hetu_brain/**/*.json'), recursive=True):
        try:
            with open(f, 'r', encoding='utf-8') as fp:
                texts.append(json.dumps(json.load(fp), ensure_ascii=False))
        except: pass
    
    full = '\n'.join(texts)
    print(f"  收集文本: {len(full):,} 字符")
    print(f"  文件数: {len(texts)}")
    return full


# ==================== 词表构建 ====================

def build_vocab(text: str) -> dict:
    """构建字符级词表"""
    chars = sorted(set(text))
    # 确保常见字符都在
    common = set("分析评估判断审查检测诊断调试优化性能瓶颈原因对比权衡决策"
                 "创造设计编写生成构建创建画图架构系统方案"
                 "解释表达沟通说明描述告诉回答讲解"
                 "执行运行部署启动操作使用实现动手实战脚本命令部署上线发布回滚"
                 "学习研究阅读了解教程原理概念机制基础入门进阶"
                 "风险安全错误故障漏洞泄漏异常崩溃攻击防御保护"
                 "专注深入细节仔细排查定位跟踪源码底层核心精准"
                 "整合总结综合协调协同协作归纳概括汇总融合")
    chars = sorted(set(list(chars) + list(common)))
    
    vocab = {c: i for i, c in enumerate(chars)}
    print(f"  词表大小: {len(vocab)} 字符")
    return vocab


# ==================== 训练 ====================

def train():
    print("=" * 50)
    print("  HeLuo-Light 神经嵌入训练")
    print("=" * 50)
    print()
    
    device = torch.device('cpu')
    
    # 1. 收集数据
    print("[1/5] 收集训练数据...")
    text = collect_text()
    
    # 2. 构建词表
    print("[2/5] 构建字符词表...")
    vocab = build_vocab(text)
    V = len(vocab)
    
    # 3. 创建模型
    print(f"[3/5] 创建 HeLuo-Light (V={V}, d=48, l=2, h=4)...")
    model = HeLuoLight(
        vocab_size=V,
        d_model=48,
        n_layers=2,
        n_heads=4,
        d_ff=96,
        max_seq_len=128
    )
    model.to(device)
    
    params = sum(p.numel() for p in model.parameters())
    param_size = params * 4 / 1024  # KB
    print(f"  参数量: {params:,} ({param_size:.0f}KB)")
    
    # 4. 编码训练数据
    print("[4/5] 编码训练数据...")
    encoded = torch.tensor([vocab.get(c, 0) for c in text], dtype=torch.long)
    
    # 5. 训练
    print("[5/5] 训练中...")
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    seq_len = 64
    batch_size = 32
    steps = 500
    
    model.train()
    t0 = time.time()
    
    for step in range(steps):
        # 随机抽取 batch
        ix = torch.randint(0, len(encoded) - seq_len - 1, (batch_size,))
        x = torch.stack([encoded[i:i+seq_len] for i in ix])
        y = torch.stack([encoded[i+1:i+seq_len+1] for i in ix])
        
        opt.zero_grad()
        out = model(x, labels=y)
        loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        
        if (step + 1) % 100 == 0:
            dt = time.time() - t0
            print(f"  step {step+1:>4}/{steps} | loss={loss.item():.4f} | {dt:.0f}s")
    
    dt = time.time() - t0
    print(f"  训练完成: {dt:.0f}s")
    
    # 6. 保存模型
    model_dir = os.path.join(os.path.dirname(__file__), 'model')
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, 'heluo_embedder.pth')
    torch.save(model.state_dict(), model_path)
    
    vocab_path = os.path.join(model_dir, 'heluo_vocab.json')
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False)
    
    model_size = os.path.getsize(model_path) / 1024
    print(f"  模型已保存: {model_path} ({model_size:.0f}KB)")
    print(f"  词表已保存: {vocab_path}")
    
    # 7. 测试嵌入质量
    print()
    print("=" * 50)
    print("  嵌入质量测试")
    print("=" * 50)
    print()
    
    model.eval()
    
    def embed(text: str) -> torch.Tensor:
        """获取文本的 48 维嵌入"""
        chars = [vocab.get(c, 0) for c in text[:128]]
        if not chars:
            return torch.zeros(48)
        x = torch.tensor([chars]).to(device)
        with torch.no_grad():
            h = model.emb(x) + model.pos[:, :x.size(1)]
            for block in model.blocks:
                h = block(h)
            return h.mean(dim=1).squeeze().cpu()
    
    def cos_sim(a, b):
        return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
    
    tests = [
        ("分析神经网络的loss曲线", "帮我分析一下模型收敛的问题", "✅ 相关"),
        ("检查SQL注入风险", "这段代码安全吗", "✅ 相关"),
        ("画系统架构图", "帮我设计微服务方案", "✅ 相关"),
        ("总结会议要点", "今天的讨论重点", "✅ 相关"),
        ("分析神经网络的loss曲线", "今天天气怎么样", "❌ 不相关"),
    ]
    
    print(f"  {'文本A':<30} {'文本B':<30} {'相似度':<8} {'预期':<10}")
    print(f"  {'─'*78}")
    
    for a, b, expected in tests:
        ea = embed(a)
        eb = embed(b)
        sim = cos_sim(ea, eb)
        ok = "✅" if (sim > 0.3) == (expected == "✅ 相关") else "❌"
        print(f"  {a:<30} {b:<30} {sim:.4f} {expected}")
    
    # 路由测试
    print()
    print("  -- 路由测试 --")
    
    # 八卦原型嵌入
    from he_embedder import TRIGRAM_SEMANTIC_DESC
    proto = {}
    for name, desc in TRIGRAM_SEMANTIC_DESC.items():
        proto[name] = embed(desc)
    
    queries = [
        "帮我分析神经网络的loss曲线",
        "检查SQL注入风险",
        "画一个系统架构图", 
        "总结一下会议",
        "写一个Python排序",
        "部署到k8s",
        "解释梯度下降原理",
        "帮我调试内存泄漏",
    ]
    name_map = {"qian":"乾","dui":"兑","li":"离","zhen":"震","xun":"巽","kan":"坎","gen":"艮","kun":"坤"}
    expected_map = {"乾":"乾","兑":"兑","离":"离","震":"震","巽":"巽","坎":"坎","艮":"艮","坤":"坤"}
    
    correct = 0
    for q in queries:
        qe = embed(q)
        scores = {n: cos_sim(qe, pe) for n, pe in proto.items()}
        best = max(scores, key=scores.get)
        name = name_map[best]
        print(f"    {name} [{scores[best]:.3f}] ← {q}")
    
    return model, vocab

if __name__ == "__main__":
    train()
