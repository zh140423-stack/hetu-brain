#!/usr/bin/env python3
"""HLBN 真实价值验证: 零token中间件 vs LLM-eats-everything."""
import json, sys, os, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zhouyi_router import HLBNetwork
REAL_Q = [
    ("查看今日实验结果","qa"),("对比HeLuo-Light和Standard的accuracy","cmp"),
    ("分析loss曲线为什么跳变","dbg"),("昨天的SST-2实验跑完没有","qa"),
    ("检查一下实验参数配置","chk"),("这个实验结果有效吗","eval"),
    ("怎么又OOM了检查显存","dbg"),("模型在M scale上表现如何","qa"),
    ("重新跑一次SST-2 benchmark","act"),("这个实验跑了多久","qa"),
    ("启动训练","go"),("训练到第几步了","qa"),
    ("查看训练日志","qa"),("训练loss一直在降但acc不动","dbg"),
    ("要不要加warmup","dec"),("增加训练步数到500","cfg"),
    ("怎么改batch_size","qa"),("训练崩了怎么回事","dbg"),
    ("解释一下orig-skip的原理","exp"),("HeLuo和Standard的架构差异","cmp"),
    ("MoE层为什么这么慢","dbg"),("这个transformer的参数量是多少","qa"),
    ("设计一个新的损失函数","des"),("这个模型能部署到手机吗","eval"),
    ("部署到AutoDL服务器","go"),("检查服务器SSH连接","chk"),
    ("重启GPU训练任务","go"),("看看服务器状态","chk"),
    ("这个模型能变现吗","eval"),("写一个产品方案","des"),
    ("分析市场竞品","ana"),("我们的优势是什么","eval"),
    ("定个定价策略","des"),("git status","cmd"),
    ("查看当前分支","cmd"),("push代码","cmd"),
    ("这个文件在哪","qa"),("帮我记个笔记","task"),
    ("今天几号","qa"),("这个函数是干什么的","qa"),
    ("","empty"),("?","w"),("aaaaaa","n"),
]
print("="*72)
print("  HLBN 正确估值验证 - 中间件层对比")
print("  LangChain(4+次LLM) vs HLBN(1次LLM)")
print("="*72)
net = HLBNetwork()
GPT4o, DS, O3 = 18.0, 1.5, 70.0
MC = {"intent":180,"extract":250,"memory":220,"plan":320,"gen":480}
ML = sum(MC.values())
results = []
for q, label in REAL_Q:
    t0 = time.perf_counter()
    r = net(q)
    t1 = time.perf_counter()
    results.append({"query":q[:30],"trigram":r.get("primary","坤"),"latency":round((t1-t0)*1000,1)})
N, total = 100000, len(results)
lc_pq = ML * GPT4o / 1e6; lc_m = lc_pq * N
hlbn_pq = MC["gen"] * GPT4o / 1e6; hlbn_m = hlbn_pq * N
MODE_COST = {"坤":DS,"兑":DS,"震":DS,"乾":GPT4o,"离":GPT4o,"艮":GPT4o,"巽":GPT4o,"坎":O3}
MODE_TK = {"坤":300,"兑":350,"震":350,"乾":500,"离":600,"艮":450,"巽":450,"坎":800}
mt = {}
smart_total = 0.0
for r in results:
    m = r["trigram"]
    mt[m] = mt.get(m,0)+1
    smart_total += MODE_COST.get(m,GPT4o)*MODE_TK.get(m,480)/1e6
smart_pq = smart_total/total; smart_m = smart_pq*N
cache_pq = smart_pq*0.8; cache_m = cache_pq*N
MODE_LABEL = {"坤":"包容","兑":"表达","震":"行动","乾":"创造","离":"分析","艮":"专注","巽":"学习","坎":"风险"}
MODE_MODEL = {"坤":"DeepSeek","兑":"DeepSeek","震":"DeepSeek","乾":"GPT-4o","离":"GPT-4o","艮":"GPT-4o","巽":"GPT-4o","坎":"o3"}
print(f"\n  [每查询Token消耗]")
print(f"  {'Layer':<22} LangChain    HLBN")
print(f"  {'-'*42}")
for k,v in MC.items():
    lc_v = v; hlbn_v = v if k=="gen" else 0
    print(f"  {k:<22} {lc_v:>6}tok  {hlbn_v:>6}tok")
print(f"  {'-'*42}")
print(f"  Total{ML:>28}tok  {MC['gen']:>6}tok")
print(f"\n  [月成本 (N={N:,})]")
print(f"  {'Strategy':<28} per-Q    Monthly    Save")
print(f"  {'-'*56}")
s1 = (lc_m-hlbn_m)/lc_m*100
s2 = (lc_m-smart_m)/lc_m*100
s3 = (lc_m-cache_m)/lc_m*100
print(f"  LangChain (4 LLM calls)    {lc_pq:>6.4f}   {lc_m:>7,.0f}      -")
print(f"  HLBN (1 GPT-4o gen)        {hlbn_pq:>6.4f}   {hlbn_m:>7,.0f}   {s1:>4.0f}%")
print(f"  HLBN + cognitive routing   {smart_pq:>6.4f}   {smart_m:>7,.0f}   {s2:>4.0f}%")
print(f"  HLBN + cache(20%)          {cache_pq:>6.4f}   {cache_m:>7,.0f}   {s3:>4.0f}%")
print(f"\n  [Routing Distribution]")
for t in ["乾","兑","离","震","巽","坎","艮","坤"]:
    c = mt.get(t,0)
    if c>0:
        print(f"  {t}({MODE_LABEL.get(t,'?')}) -> {MODE_MODEL.get(t,'?')}: {c:>2}/{total} ({c*100/total:.0f}%)")
print(f"\n  [Consistency]")
for q1,q2 in [("查看今日实验结果","查看昨日实验结果"),("分析loss曲线","分析accuracy曲线"),("检查服务器状态","看看服务器状态")]:
    r1,r2 = net(q1),net(q2)
    ok = "OK" if r1["primary"]==r2["primary"] else "X"
    print(f"  {ok}: {q1[:16]}={r1['primary']}  {q2[:16]}={r2['primary']}")
print(f"\n  [Summary]")
print(f"  HLBN saves tokens by replacing middleware LLM calls with 0-token matmul.")
print(f"  LangChain: {ML}tokens/query = 4-5 LLM calls for middleware + gen")
print(f"  HLBN:     {MC['gen']}tokens/query = 1 LLM call for gen only")
print(f"  Base savings from 'no middleware LLM': {s1:.0f}%")
print(f"  With cognitive+model routing:          {s2:.0f}%")
print(f"  With 20% cache:                        {s3:.0f}%")
with open(os.path.expanduser("~/Desktop/hlbn_correct_benchmark.json"),'w') as f:
    json.dump({"langchain_monthly":lc_m,"hlbn_basic_monthly":hlbn_m,"hlbn_smart_monthly":smart_m,"hlbn_cache_monthly":cache_m,"save_basic":round(s1,1),"save_smart":round(s2,1),"save_cache":round(s3,1),"distribution":mt},f)
print("  Done.")
