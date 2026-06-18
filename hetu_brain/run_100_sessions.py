#!/usr/bin/env python3
"""
Hetu Brain - 100 会话模拟
模拟 100 次用户交互，逐次记录大脑记忆增长、路由命中率、Token 节省曲线
"""

import json, sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
from brain import route, recall, memorize, _load_strategies, _save_strategies
from brain import learn_strategy

# ========= 100 个真实风格的用户问题 =========

QUERIES = [
    # (问题, 主题, 期望路由)
    ("帮我分析一下这个神经网络的loss曲线为什么震荡", "分析", "离"),
    ("写一个Python的快速排序算法", "代码", "乾"),
    ("总结一下今天会议的三个关键决定", "总结", "坤"),
    ("检查这段代码有没有SQL注入的风险", "安全", "坎"),
    ("什么是Transformer的位置编码", "学习", "巽"),
    ("把这个功能部署到生产环境需要几步", "部署", "震"),
    ("仔细看看这个bug的具体触发条件", "调试", "艮"),
    ("用通俗的话解释什么是梯度消失", "教学", "兑"),
    ("比较一下CNN和Transformer的区别", "对比", "离"),
    ("帮我设计一个用户登录系统的API", "设计", "乾"),
    ("优化一下这个查询的性能瓶颈在哪里", "优化", "离"),
    ("把这段Python代码改成Rust实现", "翻译", "乾"),
    ("这个项目的风险最大的三个点是什么", "风险", "坎"),
    ("画一个系统架构图描述微服务通信", "画图", "乾"),
    ("解释一下数据库的ACID特性", "教学", "兑"),
    ("帮我重构这个模块，让它更易维护", "重构", "离"),
    ("写一个Dockerfile部署这个应用", "运维", "震"),
    ("查找这个算法的时间复杂度是多少", "分析", "离"),
    ("给这个报告写一个执行摘要", "写作", "乾"),
    ("测试这个API的边界条件和异常", "测试", "坎"),
    ("深入了解PyTorch的autograd机制", "学习", "巽"),
    ("把这个JSON数据转换成CSV格式", "转换", "震"),
    ("评估一下使用微服务架构的风险", "评估", "坎"),
    ("画一个ER图描述用户订单系统", "画图", "乾"),
    ("这段代码的内存泄漏在哪里", "调试", "艮"),
    ("分布式系统的一致性算法有哪些", "学习", "巽"),
    ("帮我写一个单元测试覆盖这个函数", "测试", "坎"),
    ("把这个算法的时间复杂度从O(n²)降到O(n)", "优化", "离"),
    ("解释一下Kubernetes的Pod调度原理", "教学", "兑"),
    ("帮我设计一个限流方案", "设计", "乾"),
    ("分析一下这个系统的可用性SLA", "分析", "离"),
    ("这段Redis使用方式有什么问题", "审查", "离"),
    ("写一个bash脚本批量处理日志文件", "脚本", "震"),
    ("用三句话向非技术人员解释机器学习", "沟通", "兑"),
    ("看看这个项目的架构有没有过度设计", "审查", "离"),
    ("帮我选型：PostgreSQL还是MongoDB", "决策", "离"),
    ("画一个数据流图说明ETL过程", "画图", "乾"),
    ("这个并发问题的死锁条件是什么", "分析", "离"),
    ("把这段代码从Callback改成Async/await", "重构", "乾"),
    ("帮我调试这个奇怪的null pointer异常", "调试", "坎"),
    ("解释一下OAuth2.0的授权码流程", "教学", "兑"),
    ("写一个gRPC服务的proto文件", "设计", "乾"),
    ("分析一下这个推荐系统的冷启动问题", "分析", "离"),
    ("这个微服务的熔断机制应该怎么实现", "设计", "乾"),
    ("总结一下这个技术方案的优缺点", "总结", "坤"),
    ("检查一下这个K8s配置有没有安全风险", "安全", "坎"),
    ("帮我理解一下Rust的所有权系统", "学习", "巽"),
    ("画一个UML类图描述观察者模式", "画图", "乾"),
    ("评估一下迁移到云原生的成本和收益", "评估", "坎"),
    ("帮我写一个Rate Limiter的实现", "设计", "乾"),
    ("这个SQL查询为什么这么慢", "分析", "离"),
    ("解释一下CAP定理在实践中的取舍", "教学", "兑"),
    ("帮我设计一个灰度发布方案", "设计", "乾"),
    ("这个系统的扩展性瓶颈在哪里", "分析", "离"),
    ("写一个简单的WebSocket聊天服务", "代码", "乾"),
    ("检查一下这个依赖有没有已知漏洞", "安全", "坎"),
    ("帮我理解Transformer的Self-Attention", "学习", "巽"),
    ("把这个单体应用拆成微服务", "架构", "离"),
    ("画一个时序图描述登录流程", "画图", "乾"),
    ("这个缓存策略有哪些问题", "审查", "离"),
    ("帮我设计一个多租户数据库架构", "设计", "乾"),
    ("分析一下这个支付系统的对账逻辑", "分析", "离"),
    ("解释一下Raft协议的工作原理", "教学", "兑"),
    ("帮我写一个分布式锁的实现", "设计", "乾"),
    ("这段代码的并发安全性怎么保证", "分析", "离"),
    ("总结一下这个项目的技术债务", "总结", "坤"),
    ("帮我设计一个日志收集系统", "设计", "乾"),
    ("分析一下这个搜索系统的相关性", "分析", "离"),
    ("写一个Python装饰器实现性能监控", "代码", "乾"),
    ("检查一下这个权限模型有没有漏洞", "安全", "坎"),
    ("帮我理解Reactor和Proactor模式", "学习", "巽"),
    ("帮我优化这个图片处理管线的性能", "优化", "离"),
    ("设计一个消息队列的可靠投递方案", "设计", "乾"),
    ("分析一下这个实时计算系统的延迟", "分析", "离"),
    ("画一个网络拓扑图描述CDN架构", "画图", "乾"),
    ("评估一下引入新框架的技术风险", "评估", "坎"),
    ("帮我调试这个内存不断增加的问题", "调试", "艮"),
    ("解释一下Gossip协议在分布式中的应用", "教学", "兑"),
    ("写一个简单的ORM映射器", "设计", "乾"),
    ("这个A/B测试的实验设计有没有问题", "审查", "离"),
    ("帮我设计一个配置中心", "设计", "乾"),
    ("分析一下这个链路追踪的数据", "分析", "离"),
    ("总结一下这个性能优化的成果", "总结", "坤"),
    ("帮我理解Service Mesh的价值", "学习", "巽"),
    ("写一个Chaos Engineering的实验脚本", "测试", "坎"),
    ("这个数据一致性问题怎么解决", "分析", "离"),
    ("画一个架构演化路线图", "画图", "乾"),
    ("设计一个API网关的限流策略", "设计", "乾"),
    ("分析一下这个事件驱动架构的优劣", "分析", "离"),
    ("检查一下TLS配置是否正确", "安全", "坎"),
    ("帮我理解FPGA在AI加速中的应用", "学习", "巽"),
    ("写一个GitHub Actions的CI流水线", "运维", "震"),
    ("帮我重构这个Python项目的目录结构", "重构", "离"),
    ("设计一个Feature Flag系统", "设计", "乾"),
    ("分析一下这个AB测试的统计显著性", "分析", "离"),
    ("解释一下Sidecar模式的优缺点", "教学", "兑"),
    ("帮我写一个健康检查的端点", "代码", "乾"),
    ("这个异步任务的处理逻辑有问题", "调试", "艮"),
    ("帮我设计一个数据脱敏方案", "设计", "乾"),
    ("总结一下这个方案的风险和收益", "总结", "坤"),
    ("帮我理解向量数据库的原理", "学习", "巽"),
    ("写一个压力测试脚本", "测试", "坎"),
]

# ========= 跟踪系统 =========

def report(session, queries_done, memories, hit_rate, total_cost, total_saved):
    """每 10 会话输出一次状态"""
    if queries_done % 10 != 0:
        return
    
    net = total_saved - total_cost
    print(f"  {queries_done:>4} 次 | {memories:>3} 记忆 | {hit_rate*100:>5.0f}% 命中 | "
          f"累计花费:{total_cost:>6}t | 累计节省:{total_saved:>6}t | "
          f"净节省:{net:>+6}t", flush=True)

# ========= 主循环 =========

def main():
    print("=" * 70)
    print("  Hetu Brain - 100 会话模拟")
    print("=" * 70)
    print()
    
    # 收集当前已有的记忆做基线
    from brain import load_memory, DIRECTION_NAMES, _load_strategies
    existing_memories = sum(
        len(load_memory(d)["yang"]) + len(load_memory(d)["yin"])
        for d in DIRECTION_NAMES
    )
    
    print(f"  基线记忆: {existing_memories} 条")
    print(f"  基线策略: {len(_load_strategies()['strategies'])} 条")
    print()
    print(f"  {'会话':<6} {'记忆':<5} {'命中率':<8} {'花费t':<8} {'节省t':<8} {'净t':<8}")
    print(f"  {'─'*45}")
    
    total_cost = 0      # brain.py 调用的 token 开销
    total_saved = 0     # 记忆命中避免的重复推理
    hit_count = 0
    memory_added = 0
    memories = existing_memories
    
    for i, (query, topic, expected) in enumerate(QUERIES, 1):
        # === 1. 路由 ===
        r = route(query)
        route_output = json.dumps(r, ensure_ascii=False)
        route_cost = len(route_output) // 3
        
        # === 2. 召回 ===
        rec = recall(query)
        hit = any(x.get("relevance", 0) > 0.15 for x in rec)
        if hit:
            hit_count += 1
        
        recall_output = json.dumps([x["key"] for x in rec[:3]], ensure_ascii=False)
        recall_cost = len(recall_output) // 3
        
        call_cost = route_cost + recall_cost + 10  # 10t 基础 I/O
        total_cost += call_cost
        
        # === 3. 节省计算 ===
        # 无大脑时的成本: ~120t (续会话) 或 ~250t (新会话)
        # 我们用平均值 ~150t 作为基线
        baseline_cost = 150
        if hit:
            # 命中了: 节省了推理时间
            saved = baseline_cost - call_cost + 60  # 命中减少了推理复杂度
        else:
            saved = 0  # 未命中，没有节省
            
        total_saved += saved
        
        # === 4. 学习（每 3 次交互存 1 条记忆 + 1 条策略） ===
        if i % 3 == 0:
            try:
                memorize(f"session_{i}_topic", topic, "east")
                memory_added += 1
                # 存策略 (每 5 次)
                if i % 5 == 0:
                    learn_strategy(query[:30], r["primary_name"], "good")
            except:
                pass
        
        # 每 10 次报告
        hit_rate = hit_count / i
        total_memories = existing_memories + memory_added
        report(i, i, total_memories, hit_rate, total_cost, total_saved)
    
    # === 最终报告 ===
    net_savings = total_saved - total_cost
    
    print(f"\n{'─'*70}")
    print(f"  100 会话完成")
    print(f"{'─'*70}")
    print()
    
    # 记忆增长
    final_memories = existing_memories + memory_added
    strategies = len(_load_strategies()['strategies'])
    print(f"  记忆增长: {existing_memories} → {final_memories} (新增 {memory_added} 条)")
    print(f"  策略增长: {strategies} 条")
    print(f"  路由命中率: {hit_count}/{len(QUERIES)} = {hit_count/len(QUERIES)*100:.0f}%")
    print()
    
    # Token 结算
    print(f"  Token 结算:")
    print(f"    大脑调用总花费: {total_cost:,} tokens")
    print(f"    记忆命中总节省: {total_saved:,} tokens")
    print(f"    净节省:          {net_savings:+,} tokens")
    print(f"    每次调用平均值:  {net_savings/len(QUERIES):+.0f} tokens/次")
    print()
    
    # 分阶段看趋势
    print(f"  {'─'*50}")
    print(f"  分阶段趋势")
    print(f"  {'─'*50}")
    for phase in [20, 50, 100]:
        sub = QUERIES[:phase]
        sub_cost = sum(
            len(json.dumps(route(q), ensure_ascii=False)) // 3 + 20
            for q, _, _ in sub[:10]  # 采样
        ) * (phase / 10)
        sub_saved = sum(
            (150 if len(sub) > idx and recall(q) and any(x.get("relevance",0) > 0.15 for x in recall(q)) else 0)
            for idx, (q, _, _) in enumerate(sub)
        )
        sub_net = sub_saved - sub_cost
        print(f"    {phase:>4} 次会话: 花费={sub_cost:>6,.0f}t | 节省={sub_saved:>6}t | 净={sub_net:>+6,.0f}t")
    
    print()
    print(f"  {'─'*50}")
    print(f"  结论")
    print(f"  {'─'*50}")
    print()
    
    if net_savings > 0:
        print(f"  ✅ 100 会话后大脑开始净节省 token")
        print(f"  每会话平均净省: {net_savings/len(QUERIES):+.0f} tokens")
    else:
        print(f"  ⚠️ 100 会话后大脑仍需平衡")
        print(f"  每会话平均开销: {total_cost/len(QUERIES):.0f} tokens")
        print(f"  预计 {int(abs(net_savings)/(total_cost/len(QUERIES)))+100} 会话后回本")
    
    print(f"\n  {'='*70}")

if __name__ == "__main__":
    main()
