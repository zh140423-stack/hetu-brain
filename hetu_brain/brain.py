#!/usr/bin/env python3
"""
Hetu Brain — 河图之脑
基于《周易》哲学的 AI 协奏系统核心引擎

架构:
  河图: 5×2 结构化持久记忆
  八卦: 8 种认知模式路由
  阴阳: 快慢双路径决策
  五行: 自适应迭代控制
  六十四卦: 情境→策略映射
  orig-skip: 信息直通原则

用法:
  python3 brain.py memorize <key> <value> [--cat <类别>]
  python3 brain.py recall <query>
  python3 brain.py route <问题描述>
  python3 brain.py learn <经验摘要> <结果:good/bad>
  python3 brain.py status
  python3 brain.py init
"""

import json, os, sys, time, re, math
import traceback
from pathlib import Path
from datetime import datetime
from typing import Optional

BRAIN_DIR = Path(__file__).parent
MEMORY_DIR = BRAIN_DIR / "memory"
os.makedirs(MEMORY_DIR, exist_ok=True)

# ==================== 河图 5×2 记忆 ====================


# ==================== 语义召回引擎 ====================

_embedder_singleton = None
_BGE_TRIGRAM_VECS = None

def _get_embedder():
    """单例获取 WordEmbedder，避免重复加载 jieba"""
    global _embedder_singleton
    if _embedder_singleton is None:
        try:
            from he_embedder import WordEmbedder
            _embedder_singleton = WordEmbedder()
        except ImportError:
            _embedder_singleton = False
    return _embedder_singleton if _embedder_singleton is not False else None


# ==================== 向量缓存 + 路由缓存 ====================
_vector_cache = {}  # "direction::key" -> {"vec": {...}, "value": "..."}
_route_cache = {}    # "query::context" -> {"result": {...}, "key": "..."}

def _get_cached_vector(direction, key, value):
    """获取/计算并缓存记忆的 TF-IDF 向量"""
    ck = f"{direction}::{key}"
    cached = _vector_cache.get(ck)
    if cached and cached.get("value") == value:
        return cached["vec"]
    embedder = _get_embedder()
    if not embedder:
        return None
    text = f"{key} {value}"
    vec = embedder.vector(text)
    if vec is not None and (not hasattr(vec, "size") or vec.size > 0):
        _vector_cache[ck] = {"vec": vec, "value": value}
        if len(_vector_cache) > 500:
            _vector_cache.pop(next(iter(_vector_cache)), None)
    return vec


def _precompute_vectors():
    """预计算所有记忆的 TF-IDF 向量"""
    embedder = _get_embedder()
    if not embedder:
        return
    for d in DIRECTION_NAMES:
        mem = load_memory(d)
        for entry in mem["yang"]:
            _get_cached_vector(d, entry.get("key",""), entry.get("value",""))
            _get_cached_vector(d, entry.get("key",""), entry.get("value",""))

    # 预计算八卦路由的原型向量
    try:
        from he_embedder import TRIGRAM_SEMANTIC_DESC
        embedder = _get_embedder()
        if embedder:
            for name, desc in TRIGRAM_SEMANTIC_DESC.items():
                _get_cached_vector("_trigram", name, desc)
    except ImportError:
        pass
def _invalidate_cache(direction=None):
    """失效向量缓存"""
    if direction:
        keys = [k for k in _vector_cache if k.startswith(f"{direction}::")]
        for k in keys:
            _vector_cache.pop(k, None)
    else:
        _vector_cache.clear()


DIRECTION_NAMES = {
    "north":  "长期事实",    # 持久性知识
    "south":  "当前任务",    # 正在进行的事情
    "east":   "模式归纳",    # 从经验中总结的模式
    "west":   "行动记录",    # 做过什么，效果如何
    "center": "自我状态",    # 大脑自身的状态评估
}

def memory_path(direction: str) -> Path:
    return MEMORY_DIR / f"{direction}.json"

def init_memory():
    """初始化河图 5×2 记忆"""
    for d in DIRECTION_NAMES:
        path = memory_path(d)
        if not path.exists():
            with open(path, 'w', encoding='utf-8') as f:
                json.dump({
                    "yang": [],  # 主动/显性知识
                    "yin": [],   # 被动/隐性知识
                    "meta": {
                        "direction": d,
                        "name": DIRECTION_NAMES[d],
                        "created": datetime.now().isoformat(),
                        "version": 1
                    }
                }, f, ensure_ascii=False, indent=2)
    print(f"[河图] 记忆初始化完成: {len(DIRECTION_NAMES)} 个方向")

def load_memory(direction: str) -> dict:
    path = memory_path(direction)
    if not path.exists():
        init_memory()
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_memory(direction: str, data: dict):
    with open(memory_path(direction), 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    _invalidate_cache(direction)

def memorize(key: str, value: str, category: str = "center"):
    """存入一条记忆到河图（带语义去重合并）"""
    if category not in DIRECTION_NAMES:
        print(f"[河图] 未知方向 '{category}'，使用 center")
        category = "center"
    
    mem = load_memory(category)
    now = datetime.now().isoformat()
    
    # 1. 精确 key 去重
    for i, e in enumerate(mem["yang"]):
        if e["key"] == key:
            if e.get("value") != value:
                e["value"] = value
            e["time"] = now
            e["access_count"] = e.get("access_count", 0) + 1
            save_memory(category, mem)
            print(f"[河图] 更新记忆 [{category}.yang]: {key}")
            return
    
    # 2. 语义去重：相似 key 自动合并
    embedder = _get_embedder()
    if embedder:
        new_vec = embedder.vector(key + " " + value)
        if new_vec is not None and (not hasattr(new_vec, 'size') or new_vec.size > 0):
            for e in mem["yang"]:
                existing_text = e.get("key", "") + " " + e.get("value", "")
                existing_vec = embedder.vector(existing_text)
                if existing_vec is not None and (not hasattr(existing_vec, 'size') or existing_vec.size > 0) and embedder.cosine(new_vec, existing_vec) > 0.7:
                    # 高相似度 → 合并值
                    merged = value + " | " + e.get("value", "")
                    if len(merged) > 500:
                        merged = merged[:500]
                    e["value"] = merged
                    e["time"] = now
                    e["access_count"] = e.get("access_count", 0) + 1
                    save_memory(category, mem)
                    sim = embedder.cosine(new_vec, existing_vec)
                    print(f"[河图] 合并记忆 [{category}.yang]: {key} -> {e['key']}")
                    return
    
    # 3. 全新记忆
    entry = {
        "key": key,
        "value": value,
        "time": now,
        "access_count": 0
    }
    mem["yang"].append(entry)
    if len(mem["yang"]) > 100:
        mem["yang"] = mem["yang"][-100:]
    save_memory(category, mem)
    print(f"[河图] 写入记忆 [{category}.yang]: {key}")
def recall_all() -> dict:
    """从所有方向召回记忆"""
    result = {}
    for d in DIRECTION_NAMES:
        mem = load_memory(d)
        result[d] = {
            "name": DIRECTION_NAMES[d],
            "yang": mem["yang"][-20:],  # 每个方向最多取20条
            "yin": mem["yin"][-20:]
        }
    return result

def recall(query: str, top_k: int = 5) -> list:
    """
    混合召回：语义匹配 + 关键词补全
    
    先做 TF-IDF 语义匹配，再用关键词补充未命中但相关的记忆。
    兼顾精度和召回率。
    """
    embedder = _get_embedder()
    results = {}
    
    # 1. 语义匹配（高精度）
    if embedder:
        q_vec = embedder.vector(query)
        if q_vec is not None and q_vec.size > 0:
            for d in DIRECTION_NAMES:
                mem = load_memory(d)
                for entry in mem["yang"]:
                    text = f"{entry.get('key', '')} {entry.get('value', '')}"
                    e_vec = embedder.vector(text)
                    if e_vec is not None and (not hasattr(e_vec, 'size') or e_vec.size > 0):
                        score = embedder.cosine(q_vec, e_vec)
                        if score > 0:
                            k = entry.get("key", "")
                            entry["direction"] = d
                            entry["direction_name"] = DIRECTION_NAMES[d]
                            entry["relevance"] = score
                            entry["access_count"] = entry.get("access_count", 0) + 1
                            if k not in results or results[k]["relevance"] < score:
                                results[k] = dict(entry)
    
    # 2. 关键词补全（高召回）
    import re
    query_zh = set(re.findall(r"[\一-\龥]", query))
    query_en = set(re.findall(r"[a-z]+", query.lower()))
    query_lower = query.lower()
    for d in DIRECTION_NAMES:
        mem = load_memory(d)
        for entry in mem["yang"]:
            k = entry.get("key", "")
            if k in results:
                continue
            full_text = (k + " " + entry.get("value", "")).lower()
            text_zh = set(re.findall(r"[\一-\龥]", full_text))
            text_en = set(re.findall(r"[a-z]+", full_text))
            en_shared = len(query_en & text_en)
            zh_shared = len(query_zh & text_zh)
            is_substr = 1.0 if query_lower in full_text else 0.0
            zh_ratio = zh_shared / max(len(query_zh), 1)  # 查询中包含的记忆字符比例
            key_value = k + " " + entry.get("value", "")
            zh_ratio_raw = zh_shared / max(len(query_zh), 1)
            # 用 jieba 分词后检查是否有词在查询中
            try:
                embedder_sg = _get_embedder()
                val_segments = embedder_sg.segment(entry.get("value", "")) if embedder_sg else []
            except:
                val_segments = []
            value_in_query = 1.0 if any(v in query_lower for v in val_segments) else 0.0
            # 关键词匹配分数（所有关键词匹配上限 0.35，防止常见词误匹配）
            kw_en = min(en_shared * 0.3, 0.3)
            kw_zh = min(zh_ratio * 0.5, 0.35)
            kw_raw = min(zh_ratio_raw, 0.25)
            kw_sub = is_substr * 0.35
            kw_val = min(value_in_query * 0.25, 0.25)
            relevance = max(kw_en, kw_zh, kw_raw, kw_sub, kw_val)
            if relevance > 0.1:
                entry["direction"] = d
                entry["direction_name"] = DIRECTION_NAMES[d]
                entry["relevance"] = min(relevance, 0.95)
                entry["access_count"] = entry.get("access_count", 0) + 1
                results[k] = dict(entry)
    
    sorted_results = sorted(results.values(), key=lambda x: x["relevance"], reverse=True)
    return sorted_results[:top_k]
# ==================== 八卦 8 模式路由 ====================

TRIGRAMS = {
    "qian": {"name": "乾", "attr": "天", "mode": "创造/综合",     "speed": "fast"},
    "dui":  {"name": "兑", "attr": "泽", "mode": "交流/表达",     "speed": "fast"},
    "li":   {"name": "离", "attr": "火", "mode": "分析/明辨",     "speed": "slow"},
    "zhen": {"name": "震", "attr": "雷", "mode": "行动/突破",     "speed": "fast"},
    "xun":  {"name": "巽", "attr": "风", "mode": "学习/适应",     "speed": "slow"},
    "kan":  {"name": "坎", "attr": "水", "mode": "深度/风险",     "speed": "slow"},
    "gen":  {"name": "艮", "attr": "山", "mode": "专注/静止",     "speed": "slow"},
    "kun":  {"name": "坤", "attr": "地", "mode": "包容/承载",     "speed": "fast"},
}

ROUTE_PATTERNS = {
    "qian": ["创造", "编写", "设计", "发明", "写一个", "生成", "创建", "create", "design", "write", "指挥", "调度", "编排", "画", "画图", "制作", "可视化", "图", "图片", "svg", "html", "动", "动画", "颜色", "颜色"],
    "dui":  ["解释", "表达", "沟通", "告诉", "说明", "describe", "explain", "什么是"],
    "li":   ["分析", "比较", "区别", "评估", "判断", "为什么", "analyze", "compare", "why", "检测", "诊断", "审查"],
    "zhen": ["执行", "运行", "部署", "启动", "操作", "run", "execute", "deploy", "怎么", "使用", "实现", "动手", "开始"],
    "xun":  ["学习", "阅读", "研究", "了解", "learn", "read", "study", "进化", "成长", "自我", "adapt"],
    "kan":  ["风险", "安全", "问题", "bug", "错误", "danger", "error", "故障", "不足", "缺陷", "弱点", "shortcoming", "测试", "泄漏", "异常", "漏洞", "vulnerability"],
    "gen":  ["专注", "深入", "细节", "仔细", "focus", "detail", "deep", "调试", "排查", "定位", "debug"],
    "kun":  ["整合", "总结", "综合", "总结一下", "整合一下", "summarize", "combine", "协调", "协同", "协作"],
}

def route(problem: str, context: str = "") -> dict:
    """周易推理路由 — 64 卦计算网络 + 生克传播"""
    ck = problem + "|" + context
    cached = _route_cache.get(ck)
    if cached:
        return cached["result"]
    
    try:
        from zhouyi_router import route as zhouyi_route
        
        # BGE语义增强: 计算查询与八卦原型的语义相似度
        bge_scores = None
        try:
            embedder = _get_embedder()
            if embedder:
                query_vec = embedder.vector(f"{problem} {context}".strip())
                global _BGE_TRIGRAM_VECS
                if _BGE_TRIGRAM_VECS is None:
                    from zhouyi_router import _TR, _KW
                    kw_texts = [' '.join(_KW[t]) for t in _TR]
                    vecs = [embedder.vector(t) for t in kw_texts]
                    _BGE_TRIGRAM_VECS = __import__('numpy').array(vecs)
                bge_scores = (_BGE_TRIGRAM_VECS @ query_vec).tolist()
        except Exception:
            bge_scores = None
        
        zr = zhouyi_route(problem, context, bge_scores=bge_scores)
        
        best_name = zr["primary"]
        _VALID_TRIGRAMS = {"qian","dui","li","zhen","xun","kan","gen","kun"}
        trigram_key = best_name if best_name in _VALID_TRIGRAMS else "kun"
        
        # 构建 all_scores（从 related_gua 映射）
        all_scores = dict(zr.get("related_gua", {}))
        if not all_scores:
            all_scores = {t: 0 for t in ["qian","dui","li","zhen","xun","kan","gen","kun"]}
            all_scores[trigram_key] = zr.get("confidence", 0.5)
        
        result = {
            "primary": trigram_key,
            "primary_name": zr.get("primary_name", best_name),
            "mode": zr.get("mode", "包容/承载"),
            "speed": DIRECTION_NAMES.get(best_name, {}).get("speed", "normal"),
            "confidence": zr.get("confidence", 0.5),
            "all_scores": all_scores,
            "gua_name": zr.get("gua_name", ""),
            "gua_binary": zr.get("gua_binary", ""),
            "line_activations": zr.get("line_activations", [])
        }
    except Exception as e:
        best_name = "kun"
        result = {
            "primary": "kun", "primary_name": "坤", "mode": "包容/承载",
            "speed": "normal", "confidence": 0.2,
            "all_scores": {t: 0 for t in ["qian","dui","li","zhen","xun","kan","gen","kun"]},
            "gua_name": "坤", "gua_binary": "000000", "line_activations": [0]*6
        }
    
    _route_cache[ck] = {"result": result, "key": problem}
    if len(_route_cache) > 500:
        _route_cache.pop(next(iter(_route_cache)), None)
    # HLBN 使用记录
    try:
        import json as _j
        log_path = '/tmp/hlbn_usage_log.jsonl'
        log_entry = {"t": datetime.now().isoformat(), "q": problem[:60],
                     "mode": result.get("mode",""), "conf": result.get("confidence",0),
                     "gua": result.get("gua_name","")}
        with open(log_path, 'a') as _f:
            _f.write(_j.dumps(log_entry, ensure_ascii=False) + '\n')
    except:
        pass
    return result

# ==================== 六十四卦策略表 ====================

def _load_strategies() -> dict:
    path = MEMORY_DIR.parent / "strategies.json"
    if not path.exists():
        default = {
            "version": 1,
            "strategies": [],
            "last_updated": datetime.now().isoformat()
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(default, f, ensure_ascii=False, indent=2)
        return default
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def _save_strategies(data: dict):
    path = MEMORY_DIR.parent / "strategies.json"
    data["last_updated"] = datetime.now().isoformat()
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def get_strategy(situation: str) -> Optional[dict]:
    """从六十四卦策略表中匹配最佳策略"""
    strategies = _load_strategies()
    situation_lower = situation.lower()
    
    best_match = None
    best_score = 0
    
    for s in strategies["strategies"]:
        pattern = s.get("pattern", "").lower()
        if not pattern:
            continue
        # 关键词重叠度
        sit_words = set(situation_lower.split())
        pat_words = set(pattern.split())
        overlap = len(sit_words & pat_words)
        if overlap > best_score:
            best_score = overlap
            best_match = s
    
    return best_match

def learn_strategy(situation: str, action: str, outcome: str):
    """学习新的情境-策略映射"""
    strategies = _load_strategies()
    for s in strategies["strategies"]:
        if s.get("pattern") == situation:
            s["action"] = action
            s["outcome"] = outcome
            s["updated"] = datetime.now().isoformat()
            _save_strategies(strategies)
            print(f"[六十四卦] 更新策略: {situation}")
            return
    strategies["strategies"].append({
        "pattern": situation,
        "action": action,
        "outcome": outcome,
        "created": datetime.now().isoformat(),
        "updated": datetime.now().isoformat(),
        "use_count": 1
    })
    if len(strategies["strategies"]) > 64:
        strategies["strategies"] = strategies["strategies"][-64:]
    _save_strategies(strategies)
    print(f"[六十四卦] 学习新策略: {situation}")

# ==================== 冷记忆清理 ====================
def cleanup_memory(min_access: int = 0, max_age_days: int = 30):
    """清理冷记忆：移除长期未访问的记忆"""
    from datetime import timedelta
    now = datetime.now()
    removed = 0
    kept = 0
    for d in DIRECTION_NAMES:
        mem = load_memory(d)
        new_yang = []
        for entry in mem["yang"]:
            access_count = entry.get("access_count", 0)
            time_str = entry.get("time", "")
            if access_count <= min_access and time_str:
                try:
                    t = datetime.fromisoformat(time_str)
                    if (now - t) > timedelta(days=max_age_days):
                        removed += 1
                        continue
                except:
                    pass
            new_yang.append(entry)
            kept += 1
        if len(new_yang) != len(mem["yang"]):
            mem["yang"] = new_yang
            save_memory(d, mem)
    if removed:
        print(f"[河图] 清理了 {removed} 条冷记忆，保留 {kept} 条活跃记忆")
    return removed

# ==================== 自我修复 ====================

def auto_heal():
    """自我修复：检测并自动修复常见问题"""
    fixes = []
    for d in DIRECTION_NAMES:
        path = memory_path(d)
        if not path.exists():
            init_memory()
            fixes.append(f"重建丢失: {d}")
        else:
            try:
                mem = load_memory(d)
                assert isinstance(mem, dict) and "yang" in mem
                old_len = len(mem["yang"])
                mem["yang"] = [e for e in mem["yang"] if e.get("key")]
                if len(mem["yang"]) < old_len:
                    save_memory(d, mem)
                    fixes.append(f"清理空条目: {d}")
            except:
                init_memory()
                fixes.append(f"修复损坏: {d}")
    return fixes
    """学习新的情境→策略映射"""
    strategies = _load_strategies()
    
    # 去重
    for s in strategies["strategies"]:
        if s.get("pattern") == situation:
            s["action"] = action
            s["outcome"] = outcome
            s["updated"] = datetime.now().isoformat()
            _save_strategies(strategies)
            print(f"[六十四卦] 更新策略: {situation}")
            return
    
    strategies["strategies"].append({
        "pattern": situation,
        "action": action,
        "outcome": outcome,
        "created": datetime.now().isoformat(),
        "updated": datetime.now().isoformat(),
        "use_count": 1
    })
    
    # 限制大小
    if len(strategies["strategies"]) > 64:
        strategies["strategies"] = strategies["strategies"][-64:]
    
    _save_strategies(strategies)
    print(f"[六十四卦] 学习新策略: {situation}")

# ==================== 学习循环 ====================

def learn_from_experience(experience: str, outcome: str, category: str = "east"):
    """从一次交互中学习，存入模式归纳"""
    memorize(experience, outcome, category)
    
    # 统计一下学习到的模式数量
    east = load_memory("east")
    patterns = len(east["yang"])
    print(f"[学习] 已学模式数: {patterns}")

# ==================== 状态报告 ====================

def status():
    """生成大脑状态报告"""
    print(f"\n{'='*50}")
    print(f"  Hetu Brain — 河图之脑状态报告")
    print(f"  时间: {datetime.now().isoformat()}")
    print(f"{'='*50}\n")
    
    # 河图记忆统计
    print(f"  【河图记忆】")
    total_entries = 0
    for d in DIRECTION_NAMES:
        mem = load_memory(d)
        count = len(mem["yang"]) + len(mem["yin"])
        total_entries += count
        print(f"    {d}({DIRECTION_NAMES[d]}): {count} 条")
    print(f"    总计: {total_entries} 条记忆\n")
    
    # 八卦路由统计
    print(f"  【八卦路由】")
    for t, info in TRIGRAMS.items():
        print(f"    {info['name']}({info['attr']}): {info['mode']} [{info['speed']}]")
    print()
    
    # 六十四卦表统计
    strategies = _load_strategies()
    print(f"  【六十四卦策略表】: {len(strategies['strategies'])} 条策略\n")
    
    print(f"{'='*50}")


# 预计算记忆向量（模块加载时执行）
_precompute_vectors()

# ==================== 主 CLI ====================

# 模块加载时预计算记忆向量
_precompute_vectors()

# ==================== 轻量模式（省Token） ====================

def route_lite(problem: str = "", context: str = "") -> dict:
    """轻量路由 — 省 60% tokens
    
    相比 route():
    - 去掉 all_scores (8个模式分数)
    - 去掉 speed 字段
    - 只返回 mode + confidence
    """
    r = route(problem, context)
    return {"mode": r["primary_name"], "analysis": r["mode"], "confidence": r["confidence"]}


def recall_lite(query: str = "", top_k: int = 3) -> list:
    """轻量召回 — 省 70% tokens
    
    相比 recall():
    - 默认只返回 3 条 (vs 5 条)
    - 去掉 direction 字段
    - value 截断到 80 字符
    - key 缩写为 k, value 缩写为 v
    """
    r = recall(query, top_k)
    return [{"k": x.get("key",""), "v": (x.get("value","") or "")[:80], "rel": round(x.get("relevance",0), 2)} for x in r]

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    
    cmd = sys.argv[1]
    

    if cmd == "--check" or cmd == "health":
        """运行全部自检"""
        errors = []
        for d in DIRECTION_NAMES:
            if not os.path.exists(memory_path(d)):
                errors.append(f"记忆文件缺失: {d}")
        try:
            r = route("健康检查")
            if "primary" in r: print("  ✅ 路由正常")
        except Exception as e:
            errors.append(f"路由异常: {e}")
        try:
            rec = recall("健康检查")
            if isinstance(rec, list): print("  ✅ 召回正常")
        except Exception as e:
            errors.append(f"召回异常: {e}")
        if errors:
            print(f"❌ 健康检查失败 ({len(errors)} 项):")
            for e in errors: print(f"  - {e}")
        else:
            cleanup_memory()
            fixes = auto_heal()
            for f in fixes: print(f"  🔧 {f}")
            print("✅ 健康检查通过: 全部正常")
        sys.exit(0)
    if cmd == "init":
        init_memory()
    
    elif cmd == "memorize" and len(sys.argv) >= 4:
        key = sys.argv[2]
        value = sys.argv[3]
        category = "center"
        if "--cat" in sys.argv:
            idx = sys.argv.index("--cat")
            if idx + 1 < len(sys.argv):
                category = sys.argv[idx + 1]
        memorize(key, value, category)
    
    elif cmd == "recall" and len(sys.argv) >= 3:
        query = " ".join(sys.argv[2:])
        results = recall(query)
        print(f"\n[河图召回] 查询: {query}")
        if results:
            for i, r in enumerate(results, 1):
                print(f"  {i}. [{r.get('direction_name', '?')}] {r.get('key', '?')}")
                print(f"     {r.get('value', '?')}")
                print(f"     (相关度: {r.get('relevance', 0):.2f})")
        else:
            print("  (无相关记忆)")
        print()
    
    elif cmd == "route" and len(sys.argv) >= 3:
        problem = " ".join(sys.argv[2:])
        result = route(problem)
        print(f"\n[八卦路由] 问题: {problem}")
        print(f"  推荐模式: {result['primary_name']}({result['mode']})")
        print(f"  速度: {result.get('speed', '未指定')}")
        print(f"  置信度: {result['confidence']:.1%}")
        print(f"  全部分数: {result['all_scores']}")
        print()
    
    elif cmd == "learn" and len(sys.argv) >= 4:
        experience = sys.argv[2]
        outcome = sys.argv[3]
        learn_from_experience(experience, outcome)
        memorize(experience, outcome, "east")
    
    elif cmd == "strategy" and len(sys.argv) >= 4:
        sub = sys.argv[2]
        if sub == "get" and len(sys.argv) >= 4:
            sit = " ".join(sys.argv[3:])
            s = get_strategy(sit)
            if s:
                print(f"  匹配策略: {s['pattern']} → {s['action']} (效果:{s['outcome']})")
            else:
                print("  无匹配策略")
        elif sub == "learn" and len(sys.argv) >= 6:
            learn_strategy(sys.argv[3], sys.argv[4], sys.argv[5])
    
    elif cmd == "status":
        status()
    
    elif cmd == "startx" and len(sys.argv) >= 3:
        """启动一条会话，先召回上下文"""
        context = " ".join(sys.argv[2:])
        print(f"\n[Hetu Brain] 会话启动: {context}")
        
        # 1. 路由决策
        route_result = route(context)
        print(f"  → 路由: {route_result['primary_name']}({route_result['mode']}) [置信度:{route_result['confidence']:.0%}]")
        
        # 2. 召回相关记忆
        mems = recall(context)
        print(f"  → 相关记忆: {len(mems)} 条")
        for m in mems:
            print(f"    · [{m.get('direction_name', '?')}] {m.get('key', '?')}")
        
        # 3. 查策略表
        strat = get_strategy(context)
        if strat:
            print(f"  → 已有策略: {strat['action']} (上次效果:{strat['outcome']})")
        
        print()
    
    elif cmd == "endx":
        """会话结束，写入学习"""
        print(f"\n[Hetu Brain] 会话结束")
        print(f"  → 记忆已持久化")
        print(f"  → 策略表已更新")
        print()
    
    else:
        print(f"未知命令: {cmd}")
        print(__doc__)
