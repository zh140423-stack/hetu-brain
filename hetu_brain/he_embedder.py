#!/usr/bin/env python3
"""
Hetu Brain 语义嵌入引擎 v4 — TF-IDF（BGE 就绪）

架构:
  WordEmbedder   — 核心语义引擎（jieba + TF-IDF）
                     BGE 语义模型自动加载（模型文件存在时）

BGE 安装方式:
  pip install modelscope
  python -c "from modelscope.hub.snapshot_download import snapshot_download; 
             snapshot_download('BAAI/bge-small-zh-v1.5', cache_dir='/tmp/bge_model')"

BGE 生效条件:
  下载后重启任何使用本模块的程序，会自动检测并使用。
"""

import math, json, os, re, collections, pickle, sys, warnings
from datetime import datetime

# ==================== 语义嵌入引擎 ====================

class WordEmbedder:
    """
    TF-IDF 语义嵌入引擎（BGE 就绪）
    
    优先检测本地缓存的 BAAI/bge-small-zh-v1.5 模型，存在则使用（384 维语义向量）。
    不存在则降级到 jieba + TF-IDF（兼容 v3 所有接口）。
    """
    
    def __init__(self):
        import jieba as _jieba
        self.jieba = _jieba
        
        # 停用词表
        self.stop_words = set("的了在是有和不就都而\"\"'与及而或一个没有我们你们他们"
                              "这那哪什么怎么如何为啥多少非常很太更最至极大约"
                              "帮我请问我想需要可以是否是否让能够可能怎样就是"
                              "啊吧吗呢嗯哦哟哦")
        
        # 状态
        self._model = None
        self._use_bge = False
        self._vec_dim = None
        
        # 尝试加载 BGE
        self._try_load_bge()
    
    def _try_load_bge(self):
        """尝试从本地缓存加载 BGE 模型"""
        # 检查 HF 缓存
        hf_home = os.environ.get(
            "HF_HOME",
            os.path.expanduser("~/.cache/huggingface")
        )
        snapshots_dir = os.path.join(hf_home, "hub", 
                                     "models--BAAI--bge-small-zh-v1.5", "snapshots")
        
        model_path = None
        if os.path.isdir(snapshots_dir):
            snapshots = sorted(os.listdir(snapshots_dir))
            if snapshots:
                snap = os.path.join(snapshots_dir, snapshots[-1])
                key_files = ["model.safetensors", "pytorch_model.bin",
                             "model.onnx", "onnx/model.onnx"]
                for kf in key_files:
                    if os.path.isfile(os.path.join(snap, kf)):
                        model_path = snap
                        break
        
        # 检查 modelscope 缓存
        if not model_path:
            ms_dir = "/tmp/bge_model/BAAI/bge-small-zh-v1.5"
            if os.path.isdir(ms_dir):
                for f in os.listdir(ms_dir):
                    if f.endswith((".bin", ".safetensors", ".onnx")):
                        model_path = ms_dir
                        break
        
        if not model_path:
            return  # 没缓存，继续用 TF-IDF
        
        # 尝试加载 BGE
        try:
            # 阻止 HuggingFace Hub 联网
            old_hf = os.environ.pop('HF_HUB_OFFLINE', None)
            old_pxy = os.environ.pop('http_proxy', None)
            old_pxy2 = os.environ.pop('https_proxy', None)
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(model_path, device="cpu")
                self._use_bge = True
                self._vec_dim = self._model.get_sentence_embedding_dimension()
                print(f"  [Hetu Brain] BGE 语义模型加载成功（{self._vec_dim} 维，CPU 推理）")
        except Exception as e:
            pass
        finally:
            if old_hf: os.environ['HF_HUB_OFFLINE'] = old_hf
            if old_pxy: os.environ['http_proxy'] = old_pxy
            if old_pxy2: os.environ['https_proxy'] = old_pxy2
    
    # ── 分词 ──
    
    def segment(self, text: str) -> list:
        """分词 + 去停用词"""
        if not text or not text.strip():
            return []
        words = self.jieba.lcut(text.lower())
        return [w for w in words if w not in self.stop_words and len(w.strip()) > 0]
    
    # ── 向量化 ──
    
    def vector(self, text: str):
        """获取语义向量（numpy 数组）"""
        if self._use_bge and self._model:
            return self._bge_vector(text)
        return self._tfidf_vector(text)
    
    def _bge_vector(self, text: str):
        """BGE 模型生成 384 维语义向量"""
        import numpy as np
        if not text or not text.strip():
            return np.zeros(self._vec_dim or 384, dtype=np.float32)
        try:
            emb = self._model.encode(text, normalize_embeddings=True,
                                     show_progress_bar=False)
            return np.array(emb, dtype=np.float32)
        except Exception:
            return np.zeros(self._vec_dim or 384, dtype=np.float32)
    
    def _tfidf_vector(self, text: str):
        """jieba + TF-IDF 生成归一化向量（兼容 numpy cosine）"""
        import numpy as np
        words = self.segment(text)
        vec = collections.Counter(words)
        if not vec:
            return np.array([0.0], dtype=np.float32)
        norm = math.sqrt(sum(v*v for v in vec.values()))
        if norm == 0:
            return np.array([0.0], dtype=np.float32)
        return np.array([v / norm for v in vec.values()], dtype=np.float32)
    
    # ── 余弦相似度 ──
    
    def cosine(self, vec_a, vec_b) -> float:
        """余弦相似度（支持 numpy 数组和旧版 dict）"""
        import numpy as np
        if isinstance(vec_a, dict):
            vec_a = np.array(list(vec_a.values()), dtype=np.float32)
        if isinstance(vec_b, dict):
            vec_b = np.array(list(vec_b.values()), dtype=np.float32)
        if not hasattr(vec_a, 'size') or not hasattr(vec_b, 'size'):
            return 0.0
        if vec_a.size == 0 or vec_b.size == 0:
            return 0.0
        a_n = np.linalg.norm(vec_a)
        b_n = np.linalg.norm(vec_b)
        if a_n == 0 or b_n == 0:
            return 0.0
        return float(np.dot(vec_a, vec_b) / (a_n * b_n))
    
    # ── 文本相似度 ──
    
    def similarity(self, text_a: str, text_b: str) -> float:
        """两段文本的语义相似度"""
        return self.cosine(self.vector(text_a), self.vector(text_b))
    
    # ── 候选中找最相似 ──
    
    def most_similar(self, query: str, candidates: list, top_k: int = 5) -> list:
        """从候选中找最相似的"""
        q_vec = self.vector(query)
        c_vecs = [self.vector(c) for c in candidates]
        scored = [(self.cosine(q_vec, c_vec), c) for c_vec, c in zip(c_vecs, candidates)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{"score": s, "text": t} for s, t in scored[:top_k]]
    
    # ── 模型信息 ──
    
    def model_info(self) -> dict:
        if self._use_bge:
            return {"type": "bge", "model": "BAAI/bge-small-zh-v1.5",
                    "dim": self._vec_dim,
                    "description": "BGE 语义嵌入（512 维）"}
        return {"type": "tfidf", "model": "jieba_tfidf", "dim": None,
                "description": "jieba + TF-IDF（可升级 BGE）"}


# ==================== 八大模式语义描述 ====================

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

# ==================== 语义路由引擎 ====================

class SemanticRouter:
    """语义路由——支持 BGE/TF-IDF"""
    def __init__(self):
        self.emb = WordEmbedder()
        self._precompute()
        self._cache = {}
    
    def _precompute(self):
        self.trigram_vecs = {}
        for name, desc in TRIGRAM_SEMANTIC_DESC.items():
            self.trigram_vecs[name] = self.emb.vector(desc)
    
    def route(self, problem: str, context: str = "") -> dict:
        text = problem + " " + context
        cache_key = text[:100]
        if cache_key in self._cache:
            return dict(self._cache[cache_key])
        
        q_vec = self.emb.vector(text)
        if q_vec is None or (hasattr(q_vec, 'size') and q_vec.size == 0):
            return {"primary": "kun", "primary_name": "坤", "confidence": 0.2,
                    "mode": "包容/承载"}
        
        scores = {}
        for name, t_vec in self.trigram_vecs.items():
            scores[name] = self.emb.cosine(q_vec, t_vec)
        best = max(scores, key=scores.get)
        best_score = scores[best]
        total = sum(scores.values())
        confidence = min((best_score / max(total, 0.01)) * best_score * 3 + 0.1, 0.95)
        if best_score < 0.01:
            return {"primary": "kun", "primary_name": "坤", "confidence": 0.2,
                    "mode": "包容/承载"}
        
        name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                    "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
        mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                    "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                    "gen": "专注/静止", "kun": "包容/承载"}
        result = {
            "primary": best, "primary_name": name_map[best], "mode": mode_map[best],
            "confidence": round(confidence, 2),
            "all_scores": {name_map[k]: round(v, 3) for k, v in sorted(scores.items(), key=lambda x: -x[1])}
        }
        if len(self._cache) < 500:
            self._cache[cache_key] = result
        return result


# ==================== 语义召回引擎 ====================

class SemanticMemory:
    """语义记忆召回"""
    def __init__(self):
        self.emb = WordEmbedder()
        self.memory_dir = os.path.join(os.path.dirname(__file__), "memory")
    
    def recall(self, query: str, top_k: int = 5) -> list:
        from brain import load_memory, DIRECTION_NAMES
        q_vec = self.emb.vector(query)
        if q_vec is None or (hasattr(q_vec, 'size') and q_vec.size == 0):
            return []
        results = []
        for d in DIRECTION_NAMES:
            mem = load_memory(d)
            for entry in mem["yang"]:
                text = entry.get("key", "") + " " + entry.get("value", "")
                key_text = entry.get("key", "")
                e_vec = self.emb.vector(text)
                if hasattr(e_vec,'size') and e_vec.size > 0:
                    score = self.emb.cosine(q_vec, e_vec)
                    if score > 0.05:
                        results.append({
                            "direction": d, "direction_name": DIRECTION_NAMES[d],
                            "key": key_text, "value": entry.get("value", "")[:200],
                            "relevance": round(score, 3)
                        })
        results.sort(key=lambda x: x["relevance"], reverse=True)
        return results[:top_k]


# ==================== 自动学习器 ====================

class AutoLearner:
    """自动学习器"""
    def __init__(self):
        self.emb = WordEmbedder()
        self.router = SemanticRouter()
        self._obs_file = os.path.join(os.path.dirname(__file__), "memory", "_observations.json")
        self._ensure()
    
    def _ensure(self):
        if not os.path.exists(self._obs_file):
            with open(self._obs_file, 'w', encoding='utf-8') as f:
                json.dump({"observations": []}, f, ensure_ascii=False, indent=2)
    
    def observe(self, query: str, confidence: float, selected: str):
        data = json.load(open(self._obs_file, 'r', encoding='utf-8'))
        data["observations"].append({
            "query": query, "confidence": confidence, "selected": selected,
            "time": datetime.now().isoformat()
        })
        if len(data["observations"]) > 200:
            data["observations"] = data["observations"][-200:]
        json.dump(data, open(self._obs_file, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    
    def learn(self) -> list:
        data = json.load(open(self._obs_file, 'r', encoding='utf-8'))
        obs = data["observations"]
        if len(obs) < 3:
            return []
        queries = [o["query"] for o in obs if o["confidence"] < 0.5]
        if len(queries) < 3:
            return []
        used = set()
        clusters = []
        for i, q1 in enumerate(queries):
            if i in used: continue
            cluster = [i]; used.add(i)
            for j, q2 in enumerate(queries):
                if j in used: continue
                if self.emb.similarity(q1, q2) > 0.3:
                    cluster.append(j); used.add(j)
            if len(cluster) >= 3:
                clusters.append([queries[k] for k in cluster])
        if not clusters:
            return []
        suggestions = []
        for cluster in clusters:
            first_result = self.router.route(cluster[0])
            predicted = first_result["primary"]
            all_words = []
            for q in cluster:
                all_words.extend(self.emb.segment(q))
            word_freq = collections.Counter(all_words)
            known = set()
            for desc in TRIGRAM_SEMANTIC_DESC.values():
                for w in desc.split(): known.add(w)
            new_kw = [w for w, c in word_freq.most_common(10) if w not in known and c >= 1]
            if new_kw:
                suggestions.append({"trigram": predicted, "new_keywords": " ".join(new_kw[:5]), "queries": cluster[:5]})
        return suggestions


# ==================== 测试 ====================

if __name__ == "__main__":
    print("=" * 55)
    print("  Hetu Brain 语义引擎 v4 测试")
    print("=" * 55)
    print()
    emb = WordEmbedder()
    info = emb.model_info()
    print(f"  当前模式: {info['type']}")
    print()
    print("[1] 分词效果")
    for t in ["分析神经网络的loss曲线", "帮我写一个快速排序", "检查SQL注入风险"]:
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
    ]:
        r = router.route(q)
        print(f"  {r['primary_name']}({r['mode']}) [{r['confidence']:.0%}] ← '{q[:30]}'")
    print()
    print("=" * 55)
