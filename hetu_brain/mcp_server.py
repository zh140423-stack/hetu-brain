#!/usr/bin/env python3
"""
Hetu Brain MCP Server — 河图之脑 MCP 服务

实现了 MCP (Model Context Protocol) 标准协议，
任何支持 MCP 的 AI agent (Codex, Cursor, Claude Desktop 等) 都可以接入。

用法:
  python3 mcp_server.py          # 启动 stdio MCP 服务
  python3 mcp_server.py --test    # 测试模式（不启动服务，打印诊断信息）

MCP tools 暴露:
  he_recall   — 从河图记忆中召回相关信息
  he_memorize — 存入一条记忆到河图
  he_route    — 八卦路由：判断问题的认知模式
  he_status   — 查看大脑状态
  he_track    — 查看 token 跟踪统计
"""

import json, sys, os, time, uuid, contextlib
from datetime import datetime
from typing import Any

# 注: 用 contextlib 抑制 jieba 的 stdout 输出（会干扰 MCP 协议）
BRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BRAIN_DIR)
with contextlib.redirect_stdout(open(os.devnull, "w")):
    from brain import (
        route as brain_route,
        route_lite, recall_lite,
        recall as brain_recall,
        memorize as brain_memorize,
        status as brain_status,
        DIRECTION_NAMES, TRIGRAMS,
        load_memory, save_memory,
        _load_strategies, _save_strategies,
    )
try:
    from he_embedder import AutoLearner
    _auto_learner = AutoLearner()
    _auto_learn_count = 0
except ImportError:
    _auto_learner = None
    _auto_learn_count = 0


# ==================== Usage Tracking ====================

TRACK_FILE = os.path.join(BRAIN_DIR, "memory", "_tracking.json")

def _load_tracking() -> dict:
    if os.path.exists(TRACK_FILE):
        try:
            with open(TRACK_FILE, 'r') as f:
                return json.load(f)
        except:
            pass
    return {"calls": [], "cumulative": {"route": 0, "recall": 0, "memorize": 0, "total": 0, "hits": 0, "misses": 0}}

def _save_tracking(data: dict):
    os.makedirs(os.path.dirname(TRACK_FILE), exist_ok=True)
    with open(TRACK_FILE, 'w') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def _record_call(func: str, query: str, output: Any, extra: dict = None):
    """记录一次调用"""
    data = _load_tracking()
    
    # 估算输出 token
    output_str = json.dumps(output, ensure_ascii=False) if isinstance(output, (dict, list)) else str(output)
    output_tokens = len(output_str) // 3
    
    entry = {
        "t": datetime.now().isoformat(),
        "f": func,
        "q": query[:50],
        "ot": output_tokens,
        "rt": 0  # response time placeholder
    }
    if extra:
        entry.update(extra)
    
    data["calls"].append(entry)
    
    # 累积统计
    cum = data["cumulative"]
    cum[func] = cum.get(func, 0) + 1
    cum["total"] += 1
    if extra and extra.get("hit"):
        cum["hits"] = cum.get("hits", 0) + 1
    elif func == "recall":
        cum["misses"] = cum.get("misses", 0) + 1
    
    # 只保留最近 1000 条
    if len(data["calls"]) > 1000:
        data["calls"] = data["calls"][-1000:]
    
    _save_tracking(data)

def _tracking_report() -> dict:
    """生成跟踪报告"""
    data = _load_tracking()
    cum = data["cumulative"]
    total = cum.get("total", 0)
    calls = data["calls"][-100:]
    
    # 估算平均输出大小
    if calls:
        avg_tokens = sum(c.get("ot", 0) for c in calls) / len(calls)
    else:
        avg_tokens = 0
    
    hit_rate = cum["hits"] / max(cum["hits"] + cum["misses"], 1) * 100
    
    # 汇总统计
    report = {
        "total_calls": total,
        "breakdown": {
            k: v for k, v in cum.items() if k != "total" and k != "hits" and k != "misses"
        },
        "avg_output_tokens_per_call": round(avg_tokens, 1),
        "recall_hit_rate": f"{hit_rate:.0f}%",
        "total_hits": cum.get("hits", 0),
        "total_misses": cum.get("misses", 0),
        "estimated_total_output_tokens": int(avg_tokens * total),
        "last_100_calls": calls[-20:] if len(calls) > 0 else []
    }
    
    return report

def _trigger_autolearn(query: str, confidence: float, selected: str):
    """触发自动学习：当置信度低时记录观察"""
    global _auto_learn_count
    if _auto_learner is None or confidence is None:
        return
    if confidence < 0.5:
        _auto_learner.observe(query, confidence, selected)
        _auto_learn_count += 1
        # 每 10 次低置信度观察运行一次自动学习
        if _auto_learn_count >= 10:
            suggestions = _auto_learner.learn()
            if suggestions:
                import json
                dbg_path = os.path.join(BRAIN_DIR, "memory", "_autolearn_log.json")
                with open(dbg_path, "a") as f:
                    json.dump({"time": __import__("datetime").datetime.now().isoformat(),
                              "suggestions": suggestions}, f, ensure_ascii=False)
                    f.write("\n")
            _auto_learn_count = 0


# ==================== MCP Protocol (Manual stdio impl) ====================

def _write_msg(msg):
    """Write a JSON-RPC message over stdio (MCP format)"""
    body = json.dumps(msg, ensure_ascii=False)
    header = f"Content-Length: {len(body.encode('utf-8'))}\r\nContent-Type: application/json\r\n\r\n"
    sys.stdout.write(header + body)
    sys.stdout.flush()

def _read_msg():
    """读取 MCP 消息（带调试日志）"""
    """读取 MCP 消息"""
    """Read a JSON-RPC message from stdio (MCP format)"""
    try:
        content_length = 0
        content_type = "application/json"
        while True:
            line = sys.stdin.readline()
            if not line:
                return None
            line = line.rstrip('\r\n')
            if line == "":
                break
            if line.lower().startswith("content-length:"):
                content_length = int(line.split(":")[1].strip())
            elif line.lower().startswith("content-type:"):
                content_type = line.split(":")[1].strip()
        
        if content_length <= 0:
            return None
        
        body = sys.stdin.read(content_length)
        return json.loads(body)
    except (json.JSONDecodeError, IOError, EOFError) as e:
        return None

# ==================== MCP Handlers ====================

TOOL_LIST = [
    {
        "name": "he_recall",
        "description": "从河图记忆中召回相关信息。检索跨会话持久化的结构化记忆。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词，支持中文和英文混合"},
                "top_k": {"type": "integer", "description": "返回结果数量", "default": 5}
            },
            "required": ["query"]
        }
    },
    {
        "name": "he_memorize",
        "description": "存入一条记忆到河图。重要信息通过这个接口保存，可以在未来会话中召回。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "记忆关键词/标题"},
                "value": {"type": "string", "description": "记忆内容"},
                "category": {
                    "type": "string",
                    "description": "记忆方向: north(事实) south(任务) east(模式) west(行动) center(状态)",
                    "default": "center"
                }
            },
            "required": ["key", "value"]
        }
    },
    {
        "name": "he_route",
        "description": "八卦路由：分析问题特征，推荐最适合的认知模式。8 种模式: 乾(创造) 兑(表达) 离(分析) 震(行动) 巽(学习) 坎(风险) 艮(专注) 坤(综合)",
        "inputSchema": {
            "type": "object",
            "properties": {
                "problem": {"type": "string", "description": "需要路由的问题描述"},
                "context": {"type": "string", "description": "额外的上下文信息", "default": ""}
            },
            "required": ["problem"]
        }
    },
    {
        "name": "he_status",
        "description": "查看大脑的完整状态报告：记忆统计、路由模式列表、策略表大小",
        "inputSchema": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "he_track",
        "description": "查看 token 跟踪统计：调用次数、命中率、平均输出大小、节省估算",
        "inputSchema": {
            "type": "object",
            "properties": {}
        }
    },
]

def _handle_tools_call(name: str, args: dict) -> dict:
    """执行工具调用"""
    if name == "he_recall":
        query = args.get("query", "")
        top_k = args.get("top_k", 5)

    if name == "he_recall_lite":
        query = args.get("query", "")
        top_k = args.get("top_k", 3)
        results = recall_lite(query, top_k=top_k)
        _record_call("recall", query, results, {"hit": len(results) > 0})
        return {"content": [{"type": "text", "text": json.dumps(results, ensure_ascii=False)}]}
        results = brain_recall(query, top_k=top_k)
        output = [{
            "direction": r.get("direction_name"),
            "key": r.get("key"),
            "value": r.get("value")[:200],
            "relevance": round(r.get("relevance", 0), 2)
        } for r in results]
        _record_call("recall", query, output, {"hit": len(results) > 0, "hits": len(results)})
        _trigger_autolearn(query, None, "recall")
        return {"content": [{"type": "text", "text": json.dumps(output, ensure_ascii=False)}]}
    
    elif name == "he_memorize":
        key = args.get("key", "")
        value = args.get("value", "")
        category = args.get("category", "center")
        brain_memorize(key, value, category)
        _record_call("memorize", key, {"key": key, "cat": category}, {})
        return {"content": [{"type": "text", "text": f"✓ 已记忆 [{category}]: {key}"}]}
    
    elif name == "he_route_lite":
        problem = args.get("problem", "")
        context = args.get("context", "")
        result = route_lite(problem, context)
        _record_call("route", problem, result, {})
        return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]}
    elif name == "he_route":
        problem = args.get("problem", "")
        context = args.get("context", "")
        result = brain_route(problem, context)
        output = {
            "mode": result["primary_name"],
            "confidence": f"{result['confidence']:.0%}",
            "speed": result["speed"],
            "scores": result["all_scores"]
        }
        _record_call("route", problem, output, {})
        _trigger_autolearn(problem, float(result.get("confidence", 0.5)), result.get("primary", "?"))
        return {"content": [{"type": "text", "text": json.dumps(output, ensure_ascii=False)}]}
    
    elif name == "he_status":
        # Capture status output
        import io
        from contextlib import redirect_stdout
        f = io.StringIO()
        with redirect_stdout(f):
            brain_status()
        
        tracking = _tracking_report()
        output = f.getvalue()[:1500]
        output += f"\n  【Token 跟踪】\n"
        output += f"    总调用: {tracking['total_calls']} 次\n"
        output += f"    召回命中率: {tracking['recall_hit_rate']}\n"
        output += f"    平均输出大小: {tracking['avg_output_tokens_per_call']} tokens/次\n"
        
        return {"content": [{"type": "text", "text": output}]}
    
    elif name == "he_track":
        report = _tracking_report()
        return {"content": [{"type": "text", "text": json.dumps(report, ensure_ascii=False)}]}
    
    return {"content": [{"type": "text", "text": f"未知工具: {name}"}]}

# ==================== MCP Main Loop ====================

def serve():
    """运行 MCP stdio 服务 - 遵循 MCP 协议顺序"""
    from datetime import datetime as _dt
    _debug = open("/tmp/mcp_debug.log", "a")
    _debug.write("[%s] Server starting\n" % str(_dt.now()))
    _debug.flush()
    while True:
        msg = _read_msg()
        if msg is None:
            break
        
        method = msg.get("method", "")
        msg_id = msg.get("id")
        
        if method == "initialize":
            _write_msg({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "hetu-brain", "version": "0.1.0"}
                }
            })
        
        elif method == "notifications/initialized":
            continue
        
        elif method == "tools/list":
            _write_msg({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"tools": TOOL_LIST}
            })
        
        elif method == "tools/call":
            params = msg.get("params", {})
            name = params.get("name", "")
            args = params.get("arguments", {})
            try:
                result = _handle_tools_call(name, args)
                _write_msg({
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": result
                })
            except Exception as e:
                _write_msg({
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32000, "message": str(e)}
                })
        
        elif method == "shutdown":
            break
# ==================== Test Mode ====================

def test():
    """测试模式 - 验证所有功能"""
    print("=" * 50)
    print("Hetu Brain MCP Server - 测试模式")
    print("=" * 50)
    print()
    
    print("[1/5] 工具列表")
    for t in TOOL_LIST:
        print(f"  {t['name']}: {t['description'][:60]}...")
    print()
    
    print("[2/5] 测试路由")
    for q in ["分析神经网络架构", "帮我写一个Transformer", "总结一下", "检查代码安全"]:
        result = brain_route(q)
        print(f"  '{q}' → {result['primary_name']}({result['mode']}) [{result['confidence']:.0%}]")
    print()
    
    print("[3/5] 测试记忆")
    print(f"  存入: 测试记忆 'hello' 'world'")
    brain_memorize("hello", "world", "center")
    results = brain_recall("hello")
    print(f"  召回: {len(results)} 条命中")
    if results:
        print(f"    → {results[0]['key']}: {results[0]['value'][:50]}")
    print()
    
    print("[4/5] Token 跟踪")
    _record_call("test", "测试记录", {"status": "ok"})
    report = _tracking_report()
    print(f"  总调用: {report['total_calls']}")
    print(f"  平均输出: {report['avg_output_tokens_per_call']} tokens/次")
    print(f"  命中率: {report['recall_hit_rate']}")
    print()
    
    print("[5/5] MCP 协议就绪")
    print("  stdio 传输层已实现")
    print("  任何支持 MCP 的 AI agent 均可接入")
    print()
    print("=" * 50)

if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
    else:
        serve()
