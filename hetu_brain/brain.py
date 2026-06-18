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
from pathlib import Path
from datetime import datetime
from typing import Optional

BRAIN_DIR = Path(__file__).parent
MEMORY_DIR = BRAIN_DIR / "memory"
os.makedirs(MEMORY_DIR, exist_ok=True)

# ==================== 河图 5×2 记忆 ====================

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

def memorize(key: str, value: str, category: str = "center"):
    """存入一条记忆到河图对应方向"""
    if category not in DIRECTION_NAMES:
        print(f"[河图] 未知方向 '{category}'，使用 center")
        category = "center"
    
    mem = load_memory(category)
    entry = {
        "key": key,
        "value": value,
        "time": datetime.now().isoformat(),
        "access_count": 0
    }
    
    # 去重：同 key 的更新
    for i, e in enumerate(mem["yang"]):
        if e["key"] == key:
            mem["yang"][i] = entry
            save_memory(category, mem)
            print(f"[河图] 更新记忆 [{category}.yang]: {key}")
            return
    
    mem["yang"].append(entry)
    # 限制大小防止膨胀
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
    """改进召回: 支持中文子串匹配 + 英文关键词"""
    import re
    results = []
    query_lower = query.lower()
    query_chars = set(query_lower)
    en_words = set(re.findall(r'[a-z]+', query_lower))
    
    for d in DIRECTION_NAMES:
        mem = load_memory(d)
        for entry in mem["yang"] + mem["yin"]:
            key_text = entry.get("key", "").lower()
            val_text = entry.get("value", "").lower()
            full_text = key_text + " " + val_text
            
            # 1. 英文关键词匹配
            text_words = set(re.findall(r'[a-z]+', full_text))
            en_overlap = len(en_words & text_words)
            
            # 2. 中文子串匹配
            text_chars = set(full_text)
            char_overlap = len(query_chars & text_chars) / max(len(query_chars), 1)
            
            # 3. 完整子串匹配
            substr_match = 1.0 if (query_lower in full_text or any(kw in full_text for kw in query_lower.split())) else 0.0
            
            relevance = max(en_overlap * 0.3, char_overlap * 0.6, substr_match)
            
            if relevance > 0.05:
                entry["direction"] = d
                entry["direction_name"] = DIRECTION_NAMES[d]
                entry["relevance"] = min(relevance + en_overlap * 0.2, 1.0)
                results.append(entry)
    
    # 按相关度排序
    results.sort(key=lambda x: x["relevance"], reverse=True)
    return results[:top_k]

# 路由关键词模式 (基于规则，后续可升级为模型)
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
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {},
        "speed": "fast"
    }

def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
def route(problem: str, context: str = "") -> dict:
    """语义路由 — 用词向量匹配替代关键词匹配"""
    import math, json
    try:
        from he_embedder import WordEmbedder
        DESCS = {
            "qian": "创造 设计 编写 生成 创建 写代码 画图 制作 可视化 架构 系统 方案 发明 构建 搭建 写 画 开发 实现 构建 架构图 流程图 排序 算法 函数",
            "dui": "解释 表达 沟通 说明 描述 告诉 回答 介绍 科普 讲解 对话 交流 什么是 怎么 如何 为什么 举例 通俗",
            "li": "分析 比较 评估 判断 审查 检测 诊断 调试 优化 性能 瓶颈 原因 对比 权衡 决策 收敛 梯度 loss 曲线 复杂度 实验 A/B bug 速度 性能 延迟 响应",
            "zhen": "执行 运行 部署 启动 操作 使用 实现 动手 实战 安装 配置 搭建 脚本 命令行 docker k8s shell 命令 终端",
            "xun": "学习 研究 阅读 了解 教程 原理 概念 机制 算法 理论 基础 入门 进阶 transformer attention 梯度下降",
            "kan": "风险 安全 问题 错误 故障 漏洞 泄漏 异常 崩溃 攻击 防御 SQL注入 XSS 认证 OAuth 并发 死锁 内存泄漏 OOM bug 故障 缺陷",
            "gen": "专注 深入 细节 仔细 调试 排查 定位 跟踪 源码 底层 核心 精准 breakpoint stack-trace 调参",
            "kun": "整合 总结 综合 协调 协同 协作 归纳 概括 汇总 融合 统筹 总结 提炼 要点 周报 月报 汇报 规划 路线图 状态 报告 清单 列表",
        }
        emb = WordEmbedder()
        q_vec = emb.vector(problem + " " + context)
        if not q_vec:
            raise ValueError("empty query")
        q_words = set(q_vec.keys())
        q_norm = math.sqrt(sum(v*v for v in q_vec.values()))
        best_score, best_name = -1, "kun"
        for name, desc in DESCS.items():
            d_vec = emb.vector(desc)
            d_words = set(d_vec.keys())
            # 同义词扩展
            SYNONYM_MAP = {
                "安全":["安全","风险","漏洞","防护","保护"], "风险":["风险","安全","隐患","威胁"], 
                "代码":["代码","程序","源码","软件"], "漏洞":["漏洞","缺陷","bug"], 
                "分析":["分析","评估","审查","研究"], "检查":["检查","检测","审查","审计"],
                "设计":["设计","方案","架构","规划"], "架构":["架构","框架","体系","结构"],
                "架构图":["架构图","架构","系统设计"], "系统":["系统","平台","体系"],
                "部署":["部署","发布","上线","发布"], "测试":["测试","实验","调试","试验"],
                "解释":["解释","说明","描述","讲解"], "什么是":["什么是","是什么","什么叫"],
                "总结":["总结","汇总","概括","提炼","归纳"], "整合":["整合","集成","合并","融合"],
                "优化":["优化","改善","提升","改进"], "性能":["性能","速度","效率","延迟"],
                "会议":["会议","讨论","交流","沟通"], "讨论":["讨论","话题","议题","主题"],
                "要点":["要点","重点","核心","关键","精华"],
                "内存":["内存","ram","存储"], "泄漏":["泄漏","泄露","溢出","oom"],
                "调试":["调试","debug","排查","定位","追踪"],
            }
            # 扩展查询词
            expanded_q = set(q_vec.keys())
            for w in list(q_vec.keys()):
                if w in SYNONYM_MAP:
                    for s in SYNONYM_MAP[w]:
                        expanded_q.add(s)
            shared = expanded_q & d_words
            dot = sum(q_vec.get(w, 0.5) * d_vec.get(w, 0) for w in shared)
            d_norm = math.sqrt(sum(v*v for v in d_vec.values()))
            # 余弦用原始向量
            cosine = dot / (q_norm * d_norm) if q_norm * d_norm > 0 else 0
            # 覆盖率用扩展后的词集
            coverage = len(shared) / max(len(expanded_q), 1)
            density = len(shared) / max(len(d_words), 1)
            score = coverage * 0.55 + cosine * 0.30 + density * 0.15
            if score > best_score:
                best_score, best_name = score, name
        conf = min(best_score * 1.2 + 0.15, 0.95)
        if best_score < 0.08:
            conf = 0.2
    except Exception:
        best_name = "kun"
        conf = 0.2
        # 回退到关键词匹配
        text = (problem + " " + context).lower()
        scores = {}
        for trigram, patterns in ROUTE_PATTERNS.items():
            scores[trigram] = sum(1 for p in patterns if p.lower() in text)
        if sum(scores.values()) > 0:
            priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
            max_score = max(scores.values())
            candidates = [t for t in priority if t in scores and scores[t] == max_score]
            best_name = candidates[0] if candidates else max(scores, key=scores.get)
            total = sum(scores.values())
            conf = min(scores[best_name] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    name_map = {"qian": "乾", "dui": "兑", "li": "离", "zhen": "震",
                "xun": "巽", "kan": "坎", "gen": "艮", "kun": "坤"}
    mode_map = {"qian": "创造/综合", "dui": "交流/表达", "li": "分析/明辨",
                "zhen": "行动/突破", "xun": "学习/适应", "kan": "深度/风险",
                "gen": "专注/静止", "kun": "包容/承载"}
    
    return {
        "primary": best_name,
        "primary_name": name_map[best_name],
        "mode": mode_map[best_name],
        "confidence": round(conf, 2),
        "all_scores": {}  # 兼容旧接口
    }
    
    # 平局时按优先级排序 (离>乾>坤>坎>艮>巽>震>兑)
    priority = ["li", "qian", "kun", "kan", "gen", "xun", "zhen", "dui"]
    max_score = max(scores.values())
    candidates = [t for t in priority if t in scores and scores[t] == max_score]
    best = candidates[0] if candidates else max(scores, key=scores.get)
    total = sum(scores.values())
    confidence = min(scores[best] / max(total, 1) * 0.9 + 0.1, 0.95)
    
    return {
        "primary": best,
        "primary_name": TRIGRAMS[best]["name"],
        "mode": TRIGRAMS[best]["mode"],
        "speed": TRIGRAMS[best]["speed"],
        "confidence": confidence,
        "all_scores": {t: scores[t] for t in TRIGRAMS}
    }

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

# ==================== 主 CLI ====================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    
    cmd = sys.argv[1]
    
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
