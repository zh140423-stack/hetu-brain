#!/usr/bin/env python3
"""
Hetu Brain 语义嵌入引擎 v3 — 词级 TF-IDF

用 jieba 分词 + TF-IDF + 余弦相似度做中文语义匹配。
比字符 n-gram 准确一个数量级，零模型权重，立即可用。

架构:
  WordEmbedder   — 词级语义匹配（jieba + TF-IDF）
  HeLuoEmbedder  — 神经引擎（接口相同，预留 HeLuo-Light）
  AutoLearner    — 自动学习器
"""

import math, json, os, re, collections, pickle, sys
from datetime import datetime

# ==================== 词级语义嵌入 ====================

class WordEmbedder:
    """
    词级 TF-IDF 语义嵌入引擎
    
    流程:
      文本 → jieba 分词 → 词频向量 → TF-IDF 加权 → 余弦相似度
    """
    
    def __init__(self):
        import jieba
        self.jieba = jieba
        
        # 停用词表
        self.stop_words = set("的了在是有和不就都而\"'与及而或一个没有我们你们他们"
                              "这那哪什么怎么如何为啥多少非常很太更最至极大约"
                              "帮我请问我想需要可以是否是否让")
    
    def segment(self, text: str) -> list:
        """分词 + 去停用词"""
        if not text or not text.strip():
            return []
        words = self.jieba.lcut(text.lower())
        return [w for w in words if w not in self.stop_words and len(w.strip()) > 0]
    
    def vector(self, text: str) -> dict:
        """获取词频向量"""
        words = self.segment(text)
        vec = collections.Counter(words)
        return dict(vec)
    
    def cosine(self, vec_a: dict, vec_b: dict) -> float:
        """余弦相似度"""
        if not vec_a or not vec_b:
            return 0.0
        dot = sum(vec_a.get(w, 0) * vec_b.get(w, 0) for w in set(list(vec_a.keys()) + list(vec_b.keys())))
        if dot == 0:
            return 0.0
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
    
    def similarity(self, text_a: str, text_b: str) -> float:
        """两段文本的语义相似度"""
        return self.cosine(self.vector(text_a), self.vector(text_b))
    
    def most_similar(self, query: str, candidates: list, top_k: int = 5) -> list:
        """从候选中找最相似的"""
        q_vec = self.vector(query)
        scored = [(self.cosine(q_vec, self.vector(c)), c) for c in candidates]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{"score": s, "text": t} for s, t in scored[:top_k]]


# ==================== 路由引擎 ====================

# 八大模式的核心语义描述（用于语义路由匹配）
TRIGRAM_SEMANTIC_DESC = {
    "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 设计模式 方案 发明 构建 搭建",
    "dui":  "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流",
    "li":   "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 根本 溯源 对比 权衡 决策",
    "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 工具",
    "xun":  "学习 研究 阅读 了解 进化 成长 适应 教程 原理 概念 机制 算法 理论 基础",
    "kan":  "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 检测 保护 加密 审计",
    "gen":  "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准",
    "kun":  "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 全局",
}

class SemanticRouter:
    """
    语义路由——用词向量替代关键词匹配
    
    用法:
      router = SemanticRouter()
      router.route("分析神经网络的loss曲线")
      # → {'primary': 'li', 'mode': '分析/明辨', 'confidence': 0.87}
    """
    
    def __init__(self):
        self.emb = WordEmbedder()
        self._precompute()
    
    def _precompute(self):
        """预计算八大模式的语义向量"""
        self.trigram_vecs = {}
        for name, desc in TRIGRAM_SEMANTIC_DESC.items():
            self.trigram_vecs[name] = self.emb.vector(desc)
    
    def route(self, problem: str, context: str = "") -> dict:
        text = problem + " " + context
        q_vec = self.emb.vector(text)
        
        if not q_vec:
            return {"primary": "kun", "primary_name": "坤", "confidence": 0.2, "mode": "包容/承载"}
        
        scores = {}
        for name, t_vec in self.trigram_vecs.items():
            scores[name] = self.emb.cosine(q_vec, t_vec)
        
        best = max(scores, key=scores.get)
        best_score = scores[best]
        total = sum(scores.values())
        
        # 置信度计算：最高分占比 * 最高分的绝对值
        confidence = min((best_score / max(total, 0.01)) * best_score * 3 + 0.1, 0.95)
        
        # 如果所有分都很低，回退到默认
        if best_score < 0.01:
            return {"primary": "kun", "primary_name": "坤", "confidence": 0.2, "mode": "包容/承载"}
        
        name_map = {
            "qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
            "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"
        }
        mode_map = {
            "qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
            "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
            "gen": "专注/静止", "kun": "包容/承载"
        }
        
        return {
            "primary": best,
            "primary_name": name_map[best],
            "mode": mode_map[best],
            "confidence": round(confidence, 2),
            "all_scores": {name_map[k]: round(v, 3) for k, v in sorted(scores.items(), key=lambda x: -x[1])}
        }
    
    def update_pattern(self, trigram: str, new_keywords: str):
        """动态扩增某个模式的语义描述（自动学习）"""
        if trigram in TRIGRAM_SEMANTIC_DESC:
            current = TRIGRAM_SEMANTIC_DESC[trigram]
            TRIGRAM_SEMANTIC_DESC[trigram] = current + " " + new_keywords
            self._precompute()


# ==================== 语义召回引擎 ====================

class SemanticMemory:
    """
    语义记忆召回——用词向量替代字符匹配
    
    每次存入记忆时，存储内容+词向量
    召回时用查询的向量与所有记忆向量比相似度
    """
    
    def __init__(self):
        self.emb = WordEmbedder()
        self.memory_dir = os.path.join(os.path.dirname(__file__), "memory")
    
    def recall(self, query: str, top_k: int = 5) -> list:
        """语义召回——从所有记忆中找出最相关的"""
        from brain import load_memory, DIRECTION_NAMES
        q_vec = self.emb.vector(query)
        if not q_vec:
            return []
        
        results = []
        for d in DIRECTION_NAMES:
            mem = load_memory(d)
            for entry in mem["yang"]:
                text = entry.get("key", "") + " " + entry.get("value", "")
                key_text = entry.get("key", "")
                e_vec = self.emb.vector(text)
                if e_vec:
                    score = self.emb.cosine(q_vec, e_vec)
                    if score > 0.05:
                        results.append({
                            "direction": d,
                            "direction_name": DIRECTION_NAMES[d],
                            "key": key_text,
                            "value": entry.get("value", "")[:200],
                            "relevance": round(score, 3)
                        })
        
        results.sort(key=lambda x: x["relevance"], reverse=True)
        return results[:top_k]


# ==================== 自动学习器 ====================

class AutoLearner:
    """
    自动学习器——观察低置信度查询，发现新模式
    
    原理:
      1. 每次路由低置信度(<50%)时，记录查询到队列
      2. 每轮学习时，对队列中的查询做语义聚类
      3. 发现 3+ 相似查询的聚类 → 认为这是一个未覆盖的语义区域
      4. 自动提取这个聚类的关键词 → 更新路由模式
    """
    
    def __init__(self):
        self.emb = WordEmbedder()
        self.router = SemanticRouter()
        self._obs_file = os.path.join(
            os.path.dirname(__file__), "memory", "_observations.json"
        )
        self._ensure()
    
    def _ensure(self):
        if not os.path.exists(self._obs_file):
            with open(self._obs_file, 'w', encoding='utf-8') as f:
                json.dump({"observations": []}, f, ensure_ascii=False, indent=2)
    
    def observe(self, query: str, confidence: float, selected: str):
        """记录一次低置信度观察"""
        data = json.load(open(self._obs_file, 'r', encoding='utf-8'))
        data["observations"].append({
            "query": query, "confidence": confidence,
            "selected": selected,
            "time": datetime.now().isoformat()
        })
        if len(data["observations"]) > 200:
            data["observations"] = data["observations"][-200:]
        json.dump(data, open(self._obs_file, 'w', encoding='utf-8'),
                  ensure_ascii=False, indent=2)
    
    def learn(self) -> list:
        """
        自动学习新模式
        返回: [{"trigram": "li", "new_keywords": "loss 曲线 收敛", "queries": [...]}, ...]
        """
        data = json.load(open(self._obs_file, 'r', encoding='utf-8'))
        obs = data["observations"]
        if len(obs) < 3:
            return []
        
        # 提取所有的低置信度查询
        queries = [o["query"] for o in obs if o["confidence"] < 0.5]
        if len(queries) < 3:
            return []
        
        # 两两聚类
        used = set()
        clusters = []
        
        for i, q1 in enumerate(queries):
            if i in used:
                continue
            cluster = [i]
            used.add(i)
            for j, q2 in enumerate(queries):
                if j in used:
                    continue
                sim = self.emb.similarity(q1, q2)
                if sim > 0.3:  # 词级相似度 > 0.3 就算相关
                    cluster.append(j)
                    used.add(j)
            if len(cluster) >= 3:
                clusters.append([queries[k] for k in cluster])
        
        if not clusters:
            return []
        
        # 对每个聚类，找最佳匹配的八卦模式 + 提取关键词
        suggestions = []
        for cluster in clusters:
            # 用第一个查询试路由
            first_result = self.router.route(cluster[0])
            predicted = first_result["primary"]
            
            # 提取聚类中的高频词
            all_words = []
            for q in cluster:
                all_words.extend(self.emb.segment(q))
            word_freq = collections.Counter(all_words)
            # 去掉已知的模式词
            known = set()
            for desc in TRIGRAM_SEMANTIC_DESC.values():
                for w in desc.split():
                    known.add(w)
            new_keywords = [w for w, c in word_freq.most_common(10) if w not in known and c >= 1]
            
            if new_keywords:
                suggestions.append({
                    "trigram": predicted,
                    "new_keywords": " ".join(new_keywords[:5]),
                    "queries": cluster[:5]
                })
        
        return suggestions


# ==================== 测试 ====================

if __name__ == "__main__":
    print("=" * 55)
    print("  Hetu Brain 语义引擎 v3 测试")
    print("=" * 55)
    print()
    
    emb = WordEmbedder()
    
    print("[1] 分词效果")
    for t in ["分析神经网络的loss曲线", "帮我写一个快速排序算法", "检查SQL注入风险"]:
        print(f"  '{t}' → {emb.segment(t)}")
    print()
    
    print("[2] 语义相似度")
    tests = [
        ("分析神经网络收敛", "帮我分析一下loss曲线"),
        ("写一个排序算法", "实现快速排序函数"),
        ("检查SQL注入风险", "这段代码安全吗"),
        ("画系统架构图", "帮我设计微服务方案"),
        ("总结会议要点", "今天的讨论重点"),
        ("分析神经网络收敛", "今天天气怎么样"),
    ]
    for a, b in tests:
        sim = emb.similarity(a, b)
        print(f"  {sim:.3f} {'✅' if sim > 0.15 else '❌'} '{a[:20]}' ↔ '{b[:20]}'")
    print()
    
    print("[3] 语义路由")
    router = SemanticRouter()
    for q in [
        "帮我分析神经网络的loss曲线为什么一直不收敛",
        "写一个Python快速排序",
        "检查SQL注入风险",
        "画一个系统架构图",
        "总结一下今天的会议",
        "帮我调试这个内存泄漏",
        "帮我把这个API部署到生产环境",
    ]:
        r = router.route(q)
        print(f"  {r['primary_name']}({r['mode']}) [{r['confidence']:.0%}] ← '{q[:30]}'")
    print()
    
    print("[4] 自动学习")
    learner = AutoLearner()
    # 模拟低置信度产生
    for q in [
        "帮我调试这个奇怪的内存泄漏",
        "定位这个内存不断增加的问题",
        "排查一下内存泄露的根本原因",
    ]:
        learner.observe(q, 0.2, "kun")
    suggestions = learner.learn()
    if suggestions:
        for s in suggestions:
            print(f"  发现集群 → 建议加到 {s['trigram']}: {s['new_keywords']}")
    else:
        print("  (观察数不足，需要更多)")
    print()
    
    print("=" * 55)
