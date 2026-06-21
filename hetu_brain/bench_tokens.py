#!/usr/bin/env python3
"""
HLBN Benchmark: 路由准确性 + API 成本模拟
=======================================
测试 HLBN 网络是否能有效路由查询以降低 API 成本。
"""

import json, sys, os, time, warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zhouyi_router import HLBNetwork

# ======= 测试用例 =======
BENCH_QUERIES = [
    # --- 简单查询 (应走便宜模型) ---
    ("查看今天的训练日志", "simple_log"),
    ("昨天实验的loss是多少", "simple_qa"),
    ("发个消息给团队", "simple_action"),
    ("检查一下服务器状态", "simple_check"),
    ("这个文件在哪", "simple_qa"),
    ("帮我查一下Git提交记录", "simple_qa"),
    ("你好，早上好", "simple_greeting"),
    ("把模型跑一下", "simple_action"),
    ("这个参数是什么意思", "simple_qa"),
    ("保存一下当前配置", "simple_action"),
    ("重启服务", "simple_action"),
    ("看一下CPU占用率", "simple_check"),
    ("今天有什么新闻", "simple_qa"),
    ("写个SQL查一下用户表", "simple_task"),
    ("怎么看显存占用", "simple_qa"),

    # --- 中等查询 (需要一定推理) ---
    ("分析一下loss曲线为什么不收敛", "analyze_issue"),
    ("总结这个月的工作进展", "summarize"),
    ("对比这两种优化器的效果", "analyze_compare"),
    ("解释一下Transformer的注意力机制", "explain"),
    ("写个Python函数处理CSV", "code_gen"),
    ("这个bug可能是什么原因", "debug_analyze"),
    ("评估一下这个方案的风险", "evaluate"),
    ("画个系统架构图", "design"),
    ("设计数据库表结构", "design"),
    ("写个正则匹配邮箱", "code_gen"),

    # --- 复杂查询 (需要高端模型) ---
    ("检查这段代码的SQL注入风险", "security_audit"),
    ("分析生产环境的内存泄漏", "deep_debug"),
    ("写一个安全认证中间件要求防CSRF和XSS", "security_code"),
    ("这个分布式系统的CAP取舍怎么设计", "architecture"),
    ("分析我们的训练数据是否有偏见", "deep_analyze"),
    ("推导attention的计算复杂度", "math_derive"),
    ("优化这个模型的推理延迟到5ms以下", "performance_debug"),
    ("审计这段加密代码的安全性", "security_audit"),
    ("设计一个抗DDoS的架构方案", "architecture"),
    ("这个算法的收敛性证明有问题", "deep_analyze"),

    # --- 决策类 ---
    ("这个项目要不要继续投", "decision"),
    ("选GPT-4o还是Claude Opus", "decision"),
    ("这个方案可行吗", "decision"),

    # --- 边界情况 ---
    ("", "empty"),
    ("a", "single_char"),
    ("哈哈哈哈哈", "noise"),
]

TIER_CHEAP = {"zhen", "dui", "kun"}
TIER_MID = {"qian", "li", "gen", "xun"}
TIER_EXPENSIVE = {"kan"}

TIER_COST = {**{m: 1.0 for m in TIER_CHEAP},
             **{m: 6.0 for m in TIER_MID},
             **{m: 30.0 for m in TIER_EXPENSIVE}}

def trigram_to_mode_key(name_cn):
    m = {"乾":"qian","兑":"dui","离":"li","震":"zhen",
         "巽":"xun","坎":"kan","艮":"gen","坤":"kun"}
    return m.get(name_cn, "kun")

def run_benchmark(net, queries, repeat=3):
    results = []
    for q, label in queries:
        latencies = []
        routes = []
        for _ in range(repeat):
            t0 = time.perf_counter()
            r = net(q)
            t1 = time.perf_counter()
            latencies.append(t1 - t0)
            routes.append(r)
        r = routes[-1]
        mode_key = trigram_to_mode_key(r["primary"])
        tier = "default"
        if mode_key in TIER_CHEAP: tier = "cheap"
        elif mode_key in TIER_MID: tier = "mid"
        elif mode_key in TIER_EXPENSIVE: tier = "expensive"

        results.append({
            "query": q[:40],
            "label": label,
            "mode": r["mode"],
            "trigram": r["primary"],
            "gua": r["gua_name"],
            "tier": tier,
            "confidence": r["confidence"],
            "cost_rate": TIER_COST.get(mode_key, 6.0),
            "latency_avg": sum(latencies)/len(latencies),
            "latency_min": min(latencies),
            "latency_max": max(latencies),
            "layer_hetu": r.get("layer_hetu", 0),
            "layer_luoshu_mix": r.get("layer_luoshu_mix", 0),
        })
    return results

def print_report(results):
    from collections import Counter
    total = len(results)
    tier_cnt = Counter(r["tier"] for r in results)
    mode_cnt = Counter(r["trigram"] for r in results)

    avg_input_tokens = 350
    avg_output_tokens = 500
    total_tokens_per_query = avg_input_tokens + avg_output_tokens

    baseline_cost = total * total_tokens_per_query * 6.0 / 1_000_000
    routed_cost = sum(r["cost_rate"] * total_tokens_per_query / 1_000_000 for r in results)
    saving_pct = (1 - routed_cost / baseline_cost) * 100 if baseline_cost > 0 else 0

    print("=" * 72)
    print("  HLBN 路由能力 Benchmark Report")
    print("=" * 72)
    print()
    print(f"  测试查询总数: {total}")
    print(f"  每查询重复: 3次")
    print()

    print(f"  [路由分布]")
    print(f"  便宜层(震/兑/坤) 1/M: {tier_cnt.get('cheap',0):>3}/{total} ({tier_cnt.get('cheap',0)/total*100:.0f}%)")
    print(f"  中档层(乾/离/艮/巽) 6/M: {tier_cnt.get('mid',0):>3}/{total} ({tier_cnt.get('mid',0)/total*100:.0f}%)")
    print(f"  昂贵层(坎) 30/M: {tier_cnt.get('expensive',0):>3}/{total} ({tier_cnt.get('expensive',0)/total*100:.0f}%)")
    print()

    print(f"  [八卦模式分布]")
    for t in ["乾","兑","离","震","巽","坎","艮","坤"]:
        cnt = mode_cnt.get(t, 0)
        bar = "#" * cnt if cnt > 0 else ""
        print(f"  {t}: {cnt:>3}/{total} {bar}")
    print()

    print(f"  [成本模拟 (1000次查询)]")
    print(f"  基线(全中档 6/M): {baseline_cost * 1000 / total:.2f}")
    print(f"  HLBN 路由后:         {routed_cost * 1000 / total:.2f}")
    print(f"  节省:                 {(baseline_cost - routed_cost) * 1000 / total:.2f}")
    print(f"  节省比例:             {saving_pct:.1f}%")
    print()

    avg_cost_per_token = sum(r["cost_rate"] for r in results) / total / 1_000_000
    hlbn_monthly = 100000 * 850 * avg_cost_per_token
    bl_monthly = 100000 * 850 * 6.0 / 1_000_000

    print(f"  [月度成本估算 (10万次/月, 850 tokens/次)]")
    print(f"  无HLBN (全中档): {bl_monthly:.0f}/月")
    print(f"  有HLBN (智能路由): {hlbn_monthly:.0f}/月")
    print(f"  每月节省: {bl_monthly - hlbn_monthly:.0f}/月 ({(1-hlbn_monthly/bl_monthly)*100:.1f}%)")
    print()

    print(f"  [延迟统计]")
    all_lat = [r["latency_avg"] for r in results]
    print(f"  平均: {sum(all_lat)/len(all_lat)*1000:.1f}ms  最小: {min(all_lat)*1000:.1f}ms  最大: {max(all_lat)*1000:.1f}ms")
    print()

    print(f"  [全部路由结果]")
    print(f"  {'查询':<32} {'模式':<10} {'卦':<6} {'层级':<8} {'置信':<6} {'延迟':<8}")
    print(f"  {'-'*70}")
    for r in results:
        q_short = r["query"][:30]
        print(f"  {q_short:<32} {r['mode']:<10} {r['gua']:<6} {r['tier']:<8} {r['confidence']*100:<6.0f}% {r['latency_avg']*1000:<8.1f}ms")

    print()
    print("=" * 72)

if __name__ == "__main__":
    print("正在初始化 HLBN...")
    net = HLBNetwork()
    print()
    print(f"  架构:")
    print(f"    河图编码: 5x2 结构化语义嵌入")
    print(f"    洛书注意: 3x3 魔方核")
    print(f"    八卦激活: 8种非线性模式")
    print(f"    五行传播: 64x64 生克矩阵")
    print(f"    阴阳相变: 阈值 0.7 翻转")
    print()

    results = run_benchmark(net, BENCH_QUERIES)
    print_report(results)

    out_path = os.path.expanduser("~/Desktop/hlbn_benchmark_results.json")
    with open(out_path, 'w') as f:
        json.dump({"results": results, "summary": {
            "total": len(results),
            "cheap_pct": sum(1 for r in results if r["tier"]=="cheap")/len(results)*100,
            "mid_pct": sum(1 for r in results if r["tier"]=="mid")/len(results)*100,
            "expensive_pct": sum(1 for r in results if r["tier"]=="expensive")/len(results)*100,
            "avg_confidence": sum(r["confidence"] for r in results)/len(results),
            "avg_latency_ms": sum(r["latency_avg"] for r in results)/len(results)*1000,
            "saving_vs_mid_only": (1 - sum(r["cost_rate"] for r in results)/(len(results)*6.0))*100
        }}, f, ensure_ascii=False, indent=2)
    print(f"  完整结果已保存: {out_path}")
    print()
