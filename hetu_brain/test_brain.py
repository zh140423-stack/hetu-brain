#!/usr/bin/env python3
"""Hetu Brain 测试套件 — 每次修改前自动运行"""

import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
from brain import route, recall, memorize, load_memory, save_memory, DIRECTION_NAMES, status
import io, contextlib

passed = 0
failed = 0

def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  ✅ {name}")
    else:
        failed += 1
        print(f"  ❌ {name} {detail}")

print("═" * 50)
print("  Hetu Brain 测试套件")
print("═" * 50)

# === 路由测试 ===
print("\n[路由测试]")
r = route("分析神经网络的loss曲线")
check("分析类查询→离", r["primary_name"] == "离", f"是{r['primary_name']}")

r = route("检查SQL注入风险")
check("安全类查询→坎", r["primary_name"] == "坎", f"是{r['primary_name']}")

r = route("画一个系统架构图")
check("设计类查询→乾", r["primary_name"] == "乾", f"是{r['primary_name']}")

r = route("总结一下会议要点")
check("总结类查询→坤", r["primary_name"] == "坤", f"是{r['primary_name']}")

r = route("部署到k8s集群")
check("行动类查询→震", r["primary_name"] == "震", f"是{r['primary_name']}")

# 路由返回结构
r = route("测试")
check("route返回primary字段", "primary" in r)
check("route返回confidence字段", "confidence" in r)
check("route返回mode字段", "mode" in r)
check("route返回值都是合法类型", 
      isinstance(r["confidence"], (int, float)) and 
      isinstance(r["primary"], str) and 
      isinstance(r["primary_name"], str))

# === 记忆测试 ===
print("\n[记忆测试]")
rec = recall("分析")
check("recall返回列表", isinstance(rec, list))

# 测试记忆存取
memorize("test_key", "test_value", "center")
rec = recall("test_key")
check("memorize+recall存取正常", any(r.get("key") == "test_key" for r in rec))

# === 状态测试 ===
print("\n[状态测试]")
f = io.StringIO()
with contextlib.redirect_stdout(f):
    status()
output = f.getvalue()
check("status不崩溃", len(output) > 50)
check("status包含记忆统计", "记忆" in output)
check("status包含路由统计", "八卦" in output)

# === 边界测试 ===
print("\n[边界测试]")
r = route("")
check("空字符串路由不崩溃", isinstance(r, dict))
r = route("a" * 1000)
check("超长字符串路由不崩溃", isinstance(r, dict))
rec = recall("这是一个不存在的查询qwertyuiop123456")
check("召回不存在的查询不崩溃", isinstance(rec, list))

print(f"\n{'═'*50}")
print(f"  结果: {passed} 通过, {failed} 失败")
print(f"{'═'*50}")
sys.exit(failed)
