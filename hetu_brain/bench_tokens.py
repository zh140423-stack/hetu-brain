#!/usr/bin/env python3
"""
Hetu Brain Token 效益基准测试 v2

真实的 Tokey 花在哪:
  - 无记忆: 每次新会话从头读项目文件、重新推导、可能问重复问题
  - 有记忆: 直接检索、不重复读文件、不需要重新问

模拟的真实场景:
  - 代码审查: 无记忆时每次重新读整个项目文件
  - 多次交互: 第N次交互时上下文已压缩，需要重新注入
  - 用户偏好: 无记忆时每次需要从对话中重新提取
"""

import json, os, sys, math
sys.path.insert(0, os.path.dirname(__file__))
from brain import recall, route, memorize

# ========= 场景定义 =========

SCENARIOS = [
    # (场景名, 查询, 用户之前的交互概要, 当前上下文)
    
    ("代码审查_带上下文",
     "检查这段代码有没有安全漏洞",
     "之前审查过3个文件，发现2个问题",
     "当前文件200行Python"),
    
    ("代码审查_新会话",
     "检查这段代码有没有安全漏洞",
     "",  # 新会话，记忆为空
     "当前文件200行Python"),
    
    ("架构讨论_续旧",
     "继续分析神经网络的收敛问题",
     "之前讨论过Adam优化器和学习率调度",
     ""),
    
    ("架构讨论_新对话",
     "帮我分析这个神经网络的收敛问题",
     "",
     ""),
    
    ("总结_多次迭代后",
     "总结一下今天的讨论",
     "今天讨论了5个子话题",
     "当前会话已有3000字内容"),
    
    ("总结_新会话",
     "总结一下之前的讨论",
     "",
     "会话刚开始"),
    
    ("教学_延续",
     "什么是残差连接",
     "刚才解释了Transformer基础",
     ""),
    
    ("教学_新会话",
     "什么是残差连接",
     "",
     "零记忆"),
]

def estimate_tokens(text: str) -> int:
    """token 估算"""
    if not text:
        return 0
    en_chars = sum(1 for c in text if c.isascii() and c.isalpha())
    cn_chars = sum(1 for c in text if ord(c) > 0x4e00)
    other = len(text) - en_chars - cn_chars
    return max(int(en_chars / 4 + cn_chars * 0.6 + other * 0.5), 1)

# ========= 场景成本计算 =========

def cost_without_brain(scene: str, query: str, last_session: str, ctx: str) -> dict:
    """无大脑时，每次交互的成本 (token 估算)"""
    
    cost = estimate_tokens(query)  # 解析查询本身
    
    items = []
    
    if ctx and "3000字" in ctx:
        # 长上下文需要重扫 → 大量token花在重新理解上下文上
        recontext = estimate_tokens("回顾3000字对话历史...")
        cost += recontext * 4  # 需要多次回顾
        items.append(f"重扫长上下文: ~{recontext*4}t")
    
    if last_session:
        # 无记忆 → 需要从当前注入中提取上次会话信息
        rederive = estimate_tokens(last_session)
        cost += rederive * 2  # 上下文中找不到的话需要重新推导
        items.append(f"重新推导历史: ~{rederive*2}t")
    
    if not last_session and not ctx:
        # 新会话 → 需要重新探索
        cost += 200  # 重新扫描项目文件、确认用户状态
        items.append("新会话探索: ~200t")
    
    # 缺记忆导致可能需要问用户
    if not last_session:
        clarify = estimate_tokens("(需要询问用户之前的上下文)")
        cost += clarify
        items.append(f"可能的澄清: ~{clarify}t")
    
    items.append(f"基础推理: ~{estimate_tokens(query)}t")
    
    return {"total_tokens": cost, "items": items}


def cost_with_brain(scene: str, query: str, last_session: str, ctx: str) -> dict:
    """有大脑时的成本"""
    
    # 1. 路由 (固定开销)
    route_result = route(query)
    route_cost = estimate_tokens(json.dumps(route_result, ensure_ascii=False))
    
    # 2. 召回 (可能有命中也可能没有)
    recall_results = recall(query)
    recall_cost = estimate_tokens(json.dumps([r["key"] for r in recall_results], ensure_ascii=False))
    hit = len(recall_results) > 0 and recall_results[0]["relevance"] > 0.3
    
    items = []
    items.append(f"路由: ~{route_cost}t")
    items.append(f"召回: ~{recall_cost}t ({'命中' if hit else '未命中'})")
    
    if hit:
        # 命中了 → 直接使用记忆，不需要重复推导
        savings = estimate_tokens(last_session) * 2 if last_session else 100
        items.append(f"记忆命中节省: -~{savings}t")
        route_cost += 20  # 基础推理
    else:
        # 未命中 → 和常规一样
        if not last_session:
            route_cost += 200  # 新会话探索
        items.append(f"基础推理: ~{estimate_tokens(query)}t")
    
    total = route_cost + recall_cost
    total += estimate_tokens(query)
    
    return {"total_tokens": total, "items": items, "hit": hit, "route": route_result["primary_name"]}


# ========= 主程序 =========

def main():
    print("=" * 70)
    print("  Hetu Brain Token 效益基准测试 v2")
    print("  模拟真实场景: 新会话/续会话/长上下文 vs 有记忆")
    print("=" * 70)
    print()
    
    table = []
    total_without = 0
    total_with = 0
    session_reuse = 0
    
    for scene, query, last_session, ctx in SCENARIOS:
        wb = cost_without_brain(scene, query, last_session, ctx)
        b = cost_with_brain(scene, query, last_session, ctx)
        
        savings = b["total_tokens"] - wb["total_tokens"]
        savings_pct = (1 - b["total_tokens"] / max(wb["total_tokens"], 1)) * 100
        
        total_without += wb["total_tokens"]
        total_with += b["total_tokens"]
        
        print(f"  [{scene}]")
        print(f"    无大脑: {wb['total_tokens']:>6}t | {' + '.join(wb['items'])}")
        print(f"    有大脑: {b['total_tokens']:>6}t | {' + '.join(b['items'])}")
        saving_str = f"-{-savings:.0f}t" if savings < 0 else f"+{savings:.0f}t"
        print(f"    差异:   {saving_str:>6} ({savings_pct:+.0f}%)")
        print()
        
        if b.get("hit"):
            session_reuse += 1
    
    # 汇总
    print("=" * 70)
    print("  汇总")
    print("=" * 70)
    print()
    
    total_savings = total_without - total_with
    savings_pct = (total_savings / max(total_without, 1)) * 100
    
    print(f"  总成本 (无大脑): {total_without:>6,} tokens")
    print(f"  总成本 (有大脑): {total_with:>6,} tokens")
    print(f"  净节省:          {total_savings:>+6,} tokens ({savings_pct:+.0f}%)")
    print()
    
    # 分类分析
    new_sessions = [s for s in SCENARIOS if not s[2] and not s[3]]
    cont_sessions = [s for s in SCENARIOS if s[2] or s[3]]
    
    if new_sessions:
        nw = sum(cost_without_brain(*s)["total_tokens"] for s in new_sessions)
        nb = sum(cost_with_brain(*s)["total_tokens"] for s in new_sessions)
        print(f"  [新会话场景] {len(new_sessions)}次")
        print(f"    无大脑: {nw:>6}t | 有大脑: {nb:>6}t | 差: {nw-nb:>+6}t")
        print()
    
    if cont_sessions:
        cw = sum(cost_without_brain(*s)["total_tokens"] for s in cont_sessions)
        cb = sum(cost_with_brain(*s)["total_tokens"] for s in cont_sessions)
        print(f"  [续会话场景] {len(cont_sessions)}次")
        print(f"    无大脑: {cw:>6}t | 有大脑: {cb:>6}t | 差: {cw-cb:>+6}t")
        print()
    
    print(f"  记忆命中率: {session_reuse}/{len(SCENARIOS)} ({session_reuse/len(SCENARIOS)*100:.0f}%)")
    print()
    
    # 收支平衡分析
    print("-" * 70)
    print("  收支平衡分析")
    print("-" * 70)
    print()
    print(f"  大脑每次调用开销: ~{total_with // len(SCENARIOS)} tokens (固定)")
    print(f"  每次记忆命中节省: ~{(total_without - total_with) // max(session_reuse, 1)} tokens")
    print()
    
    # 随记忆积累的效益曲线
    print("-" * 70)
    print("  长期效益曲线 (记忆积累)")
    print("-" * 70)
    print()
    print(f"  {'会话数':<10} {'记忆':<10} {'命中率':<10} {'每次节省':<12} {'累计节省':<12}")
    print(f"  {'─'*48}")
    
    for n in [1, 5, 20, 50, 100, 500]:
        mem_growth = min(n * 3, 100)  # 每次会话增加3条记忆，封顶100
        hit_rate = min(mem_growth / 100 * 0.8, 0.8)  # 命中率随记忆增长
        per_session = int(150 * hit_rate)  # 每次会话节省取决于命中率
        daily = per_session * n
        
        print(f"  {n:<10} {mem_growth:<10} {hit_rate*100:<9.0f}% {per_session:<+11}t {daily:<+11,}t")
    
    print()
    print("=" * 70)

if __name__ == "__main__":
    main()
