#!/usr/bin/env python3
"""
河图之脑 · API 服务 v2
- API Key 认证
- 按调用量限流
- 使用量统计
- HTTP + MCP 双协议

用法:
  python3 api_server_v2.py [端口]
  
接口:
  GET  /route?q=<查询>&key=<KEY>
  GET  /recall?q=<查询>&key=<KEY>
  POST /memorize (JSON body, 需 key)
  GET  /usage?key=<KEY>
  GET  /docs
"""

import sys, os, json, io, contextlib, urllib.parse, time, hashlib, threading
from datetime import datetime, timedelta
from http.server import HTTPServer, BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(open(os.devnull, "w")):
    from brain import route, recall, memorize, status as brain_status, DIRECTION_NAMES

BRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
KEYS_FILE = os.path.join(BRAIN_DIR, "memory", "_api_keys.json")
USAGE_FILE = os.path.join(BRAIN_DIR, "memory", "_api_usage.json")

# ====== API Key 管理 ======

# 默认密钥（试用用）
_DEFAULT_KEY = "hetu-free-trial-2024"

def _load_keys():
    """加载 API Keys"""
    if os.path.exists(KEYS_FILE):
        try:
            with open(KEYS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except: pass
    return {}

def _save_keys(keys):
    os.makedirs(os.path.dirname(KEYS_FILE), exist_ok=True)
    with open(KEYS_FILE, 'w', encoding='utf-8') as f:
        json.dump(keys, f, ensure_ascii=False, indent=2)

def _init_keys():
    """初始化默认密钥"""
    keys = _load_keys()
    if not keys:
        keys[_DEFAULT_KEY] = {
            "owner": "试用用户",
            "plan": "free",
            "created": datetime.now().isoformat(),
            "daily_limit": 100,
            "enabled": True
        }
        _save_keys(keys)
    return keys

def _check_key(key):
    """验证 API Key，返回 (是否有效, 限制信息)"""
    keys = _load_keys()
    if key in keys:
        info = keys[key]
        if not info.get("enabled", True):
            return False, "此密钥已被禁用"
        return True, info
    return False, "无效的 API Key"

def _is_rate_limited(key):
    """检查是否超过限流"""
    keys = _load_keys()
    info = keys.get(key, {})
    limit = info.get("daily_limit", 100)
    if limit <= 0:  # 0 或负数 = 不限流
        return False
    
    usage = _load_usage()
    today = datetime.now().strftime("%Y-%m-%d")
    key_usage = usage.get(key, {}).get(today, 0)
    return key_usage >= limit

def _record_usage(key, endpoint):
    """记录一次 API 调用"""
    usage = _load_usage()
    today = datetime.now().strftime("%Y-%m-%d")
    if key not in usage:
        usage[key] = {}
    if today not in usage[key]:
        usage[key][today] = 0
    usage[key][today] += 1
    _save_usage(usage)

def _load_usage():
    if os.path.exists(USAGE_FILE):
        try:
            with open(USAGE_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except: pass
    return {}

def _save_usage(usage):
    os.makedirs(os.path.dirname(USAGE_FILE), exist_ok=True)
    with open(USAGE_FILE, 'w', encoding='utf-8') as f:
        json.dump(usage, f, ensure_ascii=False, indent=2)

def _get_key_from_request(self):
    """从请求中提取 API Key"""
    # 优先从 header 取
    key = self.headers.get('X-API-Key', '')
    if key:
        return key
    # 再从 query 取
    parsed = urllib.parse.urlparse(self.path)
    params = urllib.parse.parse_qs(parsed.query)
    return params.get('key', [''])[0]

# ====== API 文档页面 ======

DOCS_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>河图之脑 · API 文档</title>
<style>
*{margin:0;padding:0;box-sizing:border-box;font-family:-apple-system,'PingFang SC','Microsoft YaHei',sans-serif}
body{background:#f0f2f5;color:#1a1a2e;padding:20px;max-width:800px;margin:0 auto}
h1{font-size:22px;margin-bottom:8px;color:#6c5ce7}
h2{font-size:18px;margin:24px 0 12px;padding-bottom:6px;border-bottom:1px solid #e0e0e0}
h3{font-size:15px;margin:16px 0 8px;color:#555}
p,li{line-height:1.7;font-size:14px;color:#444}
pre{background:#1a1a2e;color:#e0e0e0;padding:12px 16px;border-radius:8px;font-size:13px;overflow:auto;margin:8px 0}
code{background:#f0f0f0;padding:2px 6px;border-radius:4px;font-size:13px}
pre code{background:transparent;padding:0}
table{width:100%;border-collapse:collapse;margin:12px 0;font-size:14px}
th,td{padding:10px 12px;text-align:left;border-bottom:1px solid #e0e0e0}
th{background:#f8f9fa;font-weight:600;color:#555}
.endpoint{background:#6c5ce7;color:#fff;padding:6px 14px;border-radius:6px;font-size:13px;display:inline-block;margin:4px 0}
.get{background:#10b981}
.post{background:#f59e0b}
.card{background:#fff;border-radius:10px;padding:20px;margin-bottom:16px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
</style>
</head>
<body>
<h1>&#x2726; 河图之脑 · API 文档</h1>
<p>版本 v2 — HTTP API 接入指南（纯中文）</p>

<div class="card">
<h2>&#x1F511; 认证方式</h2>
<p>所有 API 调用需要传入 API Key，支持两种方式：</p>
<pre><code># 方式一：HTTP Header（推荐）
curl -H "X-API-Key: 你的密钥" http://localhost:9876/route?q=测试

# 方式二：URL 参数
curl "http://localhost:9876/route?q=测试&key=你的密钥"</code></pre>
<table>
<tr><th>版本</th><th>每日限额</th><th>获取方式</th></tr>
<tr><td>免费版</td><td>100 次/天</td><td>默认密钥: hetu-free-trial-2024</td></tr>
<tr><td>专业版</td><td>不限量</td><td>购买后提供</td></tr>
</table>
</div>

<div class="card">
<h2>&#x1F504; 路由接口</h2>
<span class="endpoint get">GET</span> <code>/route?q=你的问题&key=你的密钥</code>
<p>分析问题，返回最匹配的认知模式。</p>
<pre><code>curl "http://localhost:9876/route?q=帮我分析神经网络的loss曲线&key=hetu-free-trial-2024"</code></pre>
<pre><code>{
  "primary": "li",
  "primary_name": "离",
  "mode": "分析/明辨",
  "speed": "slow",
  "confidence": 0.78,
  "all_scores": {"离":0.527, "巽":0.105}
}</code></pre>
</div>

<div class="card">
<h2>&#x1F50D; 召回接口</h2>
<span class="endpoint get">GET</span> <code>/recall?q=搜索内容&key=你的密钥</code>
<p>从记忆中召回相关信息。</p>
<pre><code>curl "http://localhost:9876/recall?q=之前的代码审查&key=hetu-free-trial-2024"</code></pre>
<pre><code>{
  "total": 3,
  "results": [
    {"direction": "模式归纳", "key": "代码风格", "value": "使用Python...", "relevance": 0.85},
    ...
  ]
}</code></pre>
</div>

<div class="card">
<h2>&#x1F4BE; 记忆接口</h2>
<span class="endpoint post">POST</span> <code>/memorize</code>
<p>存入一条记忆。</p>
<pre><code>curl -X POST "http://localhost:9876/memorize?key=hetu-free-trial-2024" \\
  -H "Content-Type: application/json" \\
  -d '{"key":"项目配置","value":"项目使用Python 3.9，依赖Flask"}'</code></pre>
</div>

<div class="card">
<h2>&#x1F4CA; 用量查询</h2>
<span class="endpoint get">GET</span> <code>/usage?key=你的密钥</code>
<p>查看当前 API 调用量。</p>
<pre><code>curl "http://localhost:9876/usage?key=hetu-free-trial-2024"</code></pre>
</div>

<div class="card">
<h2>&#x1F4B0; 定价</h2>
<table>
<tr><th>版本</th><th>价格</th><th>日限额</th><th>适用</th></tr>
<tr><td>免费版</td><td>&#x00A5;0</td><td>100次/天</td><td>个人试用</td></tr>
<tr><td>专业版</td><td>&#x00A5;128/月</td><td>不限量</td><td>小团队</td></tr>
<tr><td>企业版</td><td>&#x00A5;1280/月</td><td>不限量+专属</td><td>企业</td></tr>
</table>
</div>
</body></html>"""

# ====== HTTP 服务 ======

class BrainAPIv2(BaseHTTPRequestHandler):
    """认证 + 限流 + 统计 API"""
    
    def _json(self, data, status=200):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode('utf-8'))
    
    def _html(self, html):
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(html.encode('utf-8'))
    
    def _param(self, name, default=""):
        parsed = urllib.parse.urlparse(self.path)
        return urllib.parse.parse_qs(parsed.query).get(name, [default])[0]
    
    def _auth(self):
        """验证请求，返回 (是否通过, 错误信息)"""
        key = _get_key_from_request(self)
        if not key:
            return False, {"error": "缺少 API Key，请在 URL 加 ?key=xxx 或加 Header: X-API-Key: xxx", "docs": "/docs"}
        valid, info = _check_key(key)
        if not valid:
            return False, {"error": info, "docs": "/docs"}
        if _is_rate_limited(key):
            return False, {"error": "今日调用量已达上限，升级专业版可解除限制", "upgrade": "/docs#pricing"}
        return True, None
    
    def do_GET(self):
        path = self.path.split('?')[0]
        
        if path == '/':
            return self._html(DOCS_HTML)
        if path == '/docs':
            return self._html(DOCS_HTML)
        
        # 需要认证的接口
        authed, err = self._auth()
        if not authed:
            return self._json(err, 401)
        
        key = _get_key_from_request(self)
        
        if path == '/route':
            q = self._param("q")
            if not q: return self._json({"error":"缺少 q 参数"}, 400)
            result = route(q)
            _record_usage(key, "route")
            return self._json(result)
        
        elif path == '/recall':
            q = self._param("q")
            if not q: return self._json({"error":"缺少 q 参数"}, 400)
            results = recall(q)
            _record_usage(key, "recall")
            return self._json({
                "total": len(results),
                "results": [{"direction":r.get("direction_name"),"key":r.get("key"),
                    "value":(r.get("value","") or "")[:200],"relevance":r.get("relevance",0)} for r in results]
            })
        
        elif path == '/usage':
            usage = _load_usage()
            keys = _load_keys()
            info = keys.get(key, {})
            today = datetime.now().strftime("%Y-%m-%d")
            used = usage.get(key, {}).get(today, 0)
            limit = info.get("daily_limit", 100)
            return self._json({
                "key": key,
                "plan": info.get("plan", "free"),
                "today_usage": used,
                "daily_limit": limit if limit > 0 else "不限量",
                "remaining": (limit - used) if limit > 0 else "不限量",
                "docs": "/docs"
            })
        
        elif path == '/status':
            f = io.StringIO()
            with contextlib.redirect_stdout(f):
                brain_status()
            return self._json({"status": f.getvalue()[:1000]})
        
        elif path == '/health':
            return self._json({"status": "ok", "version": "0.2.0", "auth": "API Key"})
        
        self._json({"error": "未知路径", "docs": "/docs"}, 404)
    
    def do_POST(self):
        path = self.path.split('?')[0]
        authed, err = self._auth()
        if not authed:
            return self._json(err, 401)
        key = _get_key_from_request(self)
        
        if path == '/memorize':
            try:
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length',0))))
                memorize(body.get('key',''), body.get('value',''), body.get('category','center'))
                _record_usage(key, "memorize")
                return self._json({"status": "ok", "key": body.get('key','')})
            except Exception as e:
                return self._json({"error": str(e)}, 400)
        self._json({"error": "未知路径"}, 404)
    
    def log_message(self, *a): pass


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9876
    _init_keys()
    
    try:
        r = route("健康检查")
        print(f"  ✅ 大脑就绪: {r['primary_name']}")
    except Exception as e:
        print(f"  ❌ 大脑异常: {e}")
        sys.exit(1)
    
    print(f"\n  🌐 河图之脑 · API 服务 v2")
    print(f"  ─────────────────────────")
    print(f"  API:   http://localhost:{port}")
    print(f"  文档:  http://localhost:{port}/docs")
    print(f"  试用:  ?key=hetu-free-trial-2024")
    print(f"  认证:  Header X-API-Key 或 URL ?key=")
    print(f"\n  按 Ctrl+C 停止\n")
    
    try:
        HTTPServer(('0.0.0.0', port), BrainAPIv2).serve_forever()
    except KeyboardInterrupt:
        print("\n  服务已停止")

if __name__ == "__main__":
    main()
