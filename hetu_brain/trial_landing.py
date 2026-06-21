#!/usr/bin/env python3
"""
河图之脑 · 免费试用版 — 独立部署

目标: 一个页面解决"介绍→试用→接入"全流程
"""

import sys, os, json, time, uuid, hashlib, contextlib
sys.path.insert(0, os.path.dirname(__file__))
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

with contextlib.redirect_stdout(open(os.devnull, "w")):
    from brain import route, recall, memorize, DIRECTION_NAMES

BRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
KEYS_FILE = os.path.join(BRAIN_DIR, "memory", "_api_keys.json")
USAGE_FILE = os.path.join(BRAIN_DIR, "memory", "_api_usage.json")
FEEDBACK_FILE = os.path.join(BRAIN_DIR, "memory", "_feedback.json")

# ====== API Key 管理 ======
def _load_keys():
    if os.path.exists(KEYS_FILE):
        try: return json.load(open(KEYS_FILE,'r'))
        except: pass
    return {}
def _save_keys(k):
    os.makedirs(os.path.dirname(KEYS_FILE), exist_ok=True)
    json.dump(k, open(KEYS_FILE,'w'), ensure_ascii=False, indent=2)

def _load_usage():
    if os.path.exists(USAGE_FILE):
        try: return json.load(open(USAGE_FILE,'r'))
        except: pass
    return {}
def _save_usage(u):
    os.makedirs(os.path.dirname(USAGE_FILE), exist_ok=True)
    json.dump(u, open(USAGE_FILE,'w'), ensure_ascii=False, indent=2)

def _load_feedback():
    if os.path.exists(FEEDBACK_FILE):
        try: return json.load(open(FEEDBACK_FILE,'r'))
        except: pass
    return []
def _save_feedback(f):
    json.dump(f, open(FEEDBACK_FILE,'w'), ensure_ascii=False, indent=2)

def _gen_key():
    return "hetu_" + hashlib.md5(str(time.time()).encode()).hexdigest()[:16]

# ====== 试用页面 ======
LANDING = """<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>河图之脑 · 免费试用</title>
<style>
*{margin:0;padding:0;box-sizing:border-box;font-family:-apple-system,'PingFang SC','Microsoft YaHei',sans-serif}
body{background:#fff;color:#1a1a2e;line-height:1.6}
/* ─── 导航 ─── */
.nav{max-width:960px;margin:0 auto;padding:16px 24px;display:flex;justify-content:space-between;align-items:center}
.nav .logo{font-size:18px;font-weight:700;color:#6c5ce7}
.nav .logo span{color:#999;font-weight:400}
/* ─── Hero ─── */
.hero{background:linear-gradient(135deg,#6c5ce7,#4834d4);color:#fff;padding:60px 24px;text-align:center}
.hero h1{font-size:36px;font-weight:700;margin-bottom:12px}
.hero p{font-size:16px;opacity:.85;max-width:600px;margin:0 auto 32px;line-height:1.7}
.hero .btn{display:inline-block;background:#fff;color:#6c5ce7;padding:14px 40px;border-radius:8px;font-size:16px;font-weight:600;text-decoration:none;transition:.2s}
.hero .btn:hover{transform:translateY(-2px);box-shadow:0 8px 24px rgba(0,0,0,.2)}
.hero .stats{display:flex;gap:32px;justify-content:center;margin-top:40px;flex-wrap:wrap}
.hero .stats div{font-size:14px;opacity:.85}
.hero .stats strong{display:block;font-size:24px;opacity:1;margin-bottom:4px}
/* ─── 内容 ─── */
.section{max-width:960px;margin:0 auto;padding:48px 24px}
.section h2{font-size:22px;margin-bottom:24px;text-align:center}
/* ─── 特性 ─── */
.features{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px}
.feature{background:#f8f9fa;border-radius:10px;padding:24px;text-align:center}
.feature .icon{font-size:32px;margin-bottom:8px}
.feature h3{font-size:15px;margin-bottom:6px}
.feature p{font-size:13px;color:#888}
/* ─── 步骤 ─── */
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:16px}
.step{background:#f8f9fa;border-radius:10px;padding:24px;position:relative}
.step .num{position:absolute;top:-10px;left:-10px;background:#6c5ce7;color:#fff;width:28px;height:28px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:14px;font-weight:700}
.step h3{font-size:15px;margin-bottom:6px;margin-top:4px}
.step code{display:block;background:#1a1a2e;color:#e0e0e0;padding:10px 14px;border-radius:6px;font-size:12px;margin-top:8px;overflow:auto}
/* ─── Key 展示 ─── */
.key-box{background:#f0f0f0;border-radius:10px;padding:24px;text-align:center;margin-bottom:24px}
.key-box .key{font-size:20px;font-weight:700;color:#6c5ce7;margin:12px 0;font-family:monospace}
.key-box .hint{font-size:12px;color:#999}
/* ─── 定价 ─── */
.pricing{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:16px}
.plan{background:#f8f9fa;border-radius:10px;padding:24px;text-align:center;border:1px solid #eee}
.plan.featured{border-color:#6c5ce7;background:#f5f3ff}
.plan h3{font-size:16px;margin-bottom:8px}
.plan .price{font-size:28px;font-weight:700;color:#6c5ce7;margin:8px 0}
.plan .price span{font-size:14px;font-weight:400;color:#999}
.plan ul{list-style:none;font-size:13px;color:#666;margin:12px 0}
.plan ul li{padding:4px 0}
.plan .btn{display:inline-block;background:#6c5ce7;color:#fff;padding:10px 32px;border-radius:6px;text-decoration:none;font-size:14px;margin-top:8px}
.plan .btn.outline{background:transparent;color:#6c5ce7;border:1px solid #6c5ce7}
/* ─── API Key 结果 ─── */
#keyResult{display:none;background:#d1fae5;border-radius:10px;padding:24px;text-align:center;margin-top:16px}
#keyResult .key{font-size:18px;font-weight:700;color:#059669;font-family:monospace;word-break:break-all;margin:8px 0}
#keyResult .hint{font-size:12px;color:#888}
/* ─── 反馈 ─── */
.feedback textarea{width:100%;padding:12px;border:1px solid #e0e0e0;border-radius:8px;font-size:14px;min-height:80px;resize:vertical;margin-bottom:12px}
.feedback .btn{background:#6c5ce7;color:#fff;padding:10px 24px;border-radius:6px;border:none;font-size:14px;cursor:pointer}
.feedback .btn:hover{opacity:.9}
/* ─── FAQ ─── */
.faq-item{padding:12px 0;border-bottom:1px solid #f0f0f0}
.faq-item strong{font-size:14px}
.faq-item p{font-size:13px;color:#666;margin-top:4px}
/* ─── Footer ─── */
.footer{text-align:center;padding:32px;color:#999;font-size:12px}
/* ─── Toast ─── */
.toast{position:fixed;bottom:24px;right:24px;padding:12px 24px;border-radius:8px;color:#fff;font-size:14px;z-index:999;display:none}
.toast.show{display:block}
.toast.ok{background:#00b894}
.toast.err{background:#d63031}
</style>
</head>
<body>

<div class="nav">
  <div class="logo">&#x2726; 河图之脑 <span>· 免费试用</span></div>
  <a href="#pricing" style="text-decoration:none;font-size:13px;color:#6c5ce7">定价</a>
</div>

<!-- Hero -->
<div class="hero">
  <h1>给 AI 装一个会自己成长的外置大脑</h1>
  <p>省 30-50% API 费用 · 跨会话记忆 · 不绑定平台 · 越用越聪明</p>
  <a class="btn" href="#" onclick="getKey();return false">&#x1F511; 免费获取 API Key</a>
  <div id="keyResult"></div>
  <div class="stats">
    <div><strong>&#x2705;</strong>跨会话记忆</div>
    <div><strong>&#x26A1;</strong>0.1ms 响应</div>
    <div><strong>&#x1F4B0;</strong>省 30-50% 费用</div>
    <div><strong>&#x1F9E0;</strong>自动进化</div>
  </div>
</div>

<!-- 特性 -->
<div class="section">
  <h2>&#x2728; 为什么要用河图之脑</h2>
  <div class="features">
    <div class="feature"><div class="icon">&#x1F4BE;</div><h3>跨会话记忆</h3><p>今天聊完明天回来，大脑还记得。不会重复问同样的问题</p></div>
    <div class="feature"><div class="icon">&#x26A1;</div><h3>0.1ms 响应</h3><p>jieba TF-IDF 语义匹配，零 LLM 调用，本地瞬时响应</p></div>
    <div class="feature"><div class="icon">&#x1F4B0;</div><h3>省 30-50% Token</h3><p>记忆命中后免重复推理。100 会话后净省 2,790+ tokens</p></div>
    <div class="feature"><div class="icon">&#x1F9E0;</div><h3>自动进化</h3><p>路由不准了自己学，记忆不准了自己调，越用越聪明</p></div>
  </div>
</div>

<!-- 如何接入 -->
<div class="section">
  <h2>&#x1F4CB; 三步接入</h2>
  <div class="steps">
    <div class="step">
      <div class="num">1</div>
      <h3>获取 API Key</h3>
      <p>点击上方按钮，自动生成免费 Key</p>
      <code>Key: hetu_xxxxxxxxxxxxxxxx</code>
    </div>
    <div class="step">
      <div class="num">2</div>
      <h3>测试路由</h3>
      <p>验证大脑是否正常工作</p>
      <code>curl "localhost:9876/route?q=分析代码&key=你的Key"</code>
    </div>
    <div class="step">
      <div class="num">3</div>
      <h3>接入你的工具</h3>
      <p>MCP 协议 / HTTP API 任选</p>
      <code># MCP: python3 mcp_server.py<br># API: curl localhost:9876</code>
    </div>
  </div>
</div>

<!-- 定价 -->
<div class="section" id="pricing">
  <h2>&#x1F4B5; 定价</h2>
  <div class="pricing">
    <div class="plan featured">
      <h3>&#x1F9F0; 免费版</h3>
      <div class="price">¥0</div>
      <ul><li>每天 100 次 API 调用</li><li>54 条记忆上限</li><li>HTTP API 接入</li><li>社区支持</li></ul>
      <a class="btn" href="#" onclick="getKey();return false">立即试用</a>
    </div>
    <div class="plan">
      <h3>&#x1F680; 专业版</h3>
      <div class="price">¥128 <span>/月</span></div>
      <ul><li>不限量 API 调用</li><li>无限记忆</li><li>MCP 完整接入</li><li>99% SLA</li><li>优先支持</li></ul>
      <a class="btn outline" href="#" onclick="alert('请联系我们开通: GitHub Issues')">联系开通</a>
    </div>
    <div class="plan">
      <h3>&#x1F3E2; 企业版</h3>
      <div class="price">¥1,280 <span>/月</span></div>
      <ul><li>专属实例部署</li><li>数据不出服务器</li><li>SLA 99.9%</li><li>专属模型训练</li><li>7x24 支持</li></ul>
      <a class="btn outline" href="#" onclick="alert('请联系我们: GitHub Issues')">联系开通</a>
    </div>
  </div>
</div>

<!-- 反馈 -->
<div class="section" id="feedback">
  <h2>&#x1F4AC; 反馈</h2>
  <p style="text-align:center;color:#888;font-size:14px;margin-bottom:16px">用了之后有什么想法？告诉我们，帮你改进</p>
  <div class="feedback" style="max-width:500px;margin:0 auto">
    <textarea id="fbText" placeholder="写写你的使用感受、遇到的问题、想要的功能..."></textarea>
    <button class="btn" onclick="submitFeedback()">提交反馈</button>
  </div>
</div>

<!-- FAQ -->
<div class="section">
  <h2>&#x2753; 常见问题</h2>
  <div class="faq-item"><strong>需要 GPU 吗？</strong><p>不需要，全部在 CPU 上运行。</p></div>
  <div class="faq-item"><strong>数据安全吗？</strong><p>所有数据存本地，我们看不到。</p></div>
  <div class="faq-item"><strong>支持哪些平台？</strong><p>任何支持 HTTP 或 MCP 协议的 AI 工具都能接。</p></div>
  <div class="faq-item"><strong>免费版和专业版什么区别？</strong><p>免费版每天 100 次调用，专业版不限量。</p></div>
</div>

<div class="footer">&#x2726; 河图之脑 · Built with &#x1F49C; in China</div>

<div class="toast" id="toast"></div>

<script>
function toast(msg,type='ok'){
  const t=document.getElementById('toast');
  t.textContent=msg;t.className='toast show '+type;
  setTimeout(()=>t.classList.remove('show'),3000)
}

async function getKey(){
  const r=await fetch('/api/trial');
  const d=await r.json();
  if(d.key){
    document.getElementById('keyResult').innerHTML=
      '<div style="font-size:14px;color:#059669;margin-bottom:8px">&#x2728; 你的免费 API Key</div>'+
      '<div class="key">'+d.key+'</div>'+
      '<div class="hint">每天 100 次免费调用 · 复制后开始使用</div>'+
      '<div style="margin-top:12px;text-align:left;background:#fff;padding:12px;border-radius:6px;font-size:12px">'+
      '<strong>快速测试：</strong><br>'+
      'curl "localhost:9876/route?q=分析代码&key='+d.key+'"</div>';
    document.getElementById('keyResult').style.display='block';
    toast('免费 Key 已生成！');
  } else {
    toast('生成失败，请稍后重试','err');
  }
}

async function submitFeedback(){
  const text=document.getElementById('fbText').value.trim();
  if(!text){toast('请填写反馈内容','err');return}
  const r=await fetch('/api/feedback?text='+encodeURIComponent(text));
  const d=await r.json();
  if(d.status==='ok'){
    toast('感谢反馈！我们会认真阅读');
    document.getElementById('fbText').value='';
  } else {
    toast('提交失败','err');
  }
}
</script>
</body></html>"""

# ====== HTTP 服务 ======
class TrialServer(BaseHTTPRequestHandler):
    def _json(self, data, status=200):
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Access-Control-Allow-Origin','*')
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode('utf-8'))
    def _html(self, s):
        self.send_response(200)
        self.send_header('Content-Type','text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(s.encode('utf-8'))
    def _p(self, n, default=""):
        return parse_qs(urlparse(self.path).query).get(n, [default])[0]
    def _get_key(self):
        k = self.headers.get('X-API-Key','') or self._p('key','')
        return k
    def _check_key(self, key):
        keys = _load_keys()
        if key in keys and keys[key].get("enabled", True):
            return True, keys[key]
        return False, "无效的 API Key"
    def _check_limit(self, key):
        keys = _load_keys()
        info = keys.get(key, {})
        limit = info.get("daily_limit", 100)
        if limit <= 0: return False
        usage = _load_usage()
        today = time.strftime("%Y-%m-%d")
        return usage.get(key,{}).get(today,0) >= limit
    def _record(self, key, endpoint):
        usage = _load_usage()
        today = time.strftime("%Y-%m-%d")
        usage.setdefault(key,{});
        usage[key].setdefault(today,0);
        usage[key][today] += 1
        _save_usage(usage)

    def do_GET(self):
        p = urlparse(self.path).path
        
        if p == '/': return self._html(LANDING)
        if p == '/docs':
            import urllib.parse
            return self._html(LANDING.replace('action="/api/feedback"','').replace('/api/feedback','/api/feedback'))
        
        # 生成试用 Key
        if p == '/api/trial':
            key = _gen_key()
            keys = _load_keys()
            keys[key] = {"owner":"试用用户","plan":"free","created":time.strftime("%Y-%m-%d %H:%M:%S"),"daily_limit":100,"enabled":True}
            _save_keys(keys)
            return self._json({"status":"ok","key":key,"daily_limit":100,"docs":"/docs"})
        
        # 提交反馈
        if p == '/api/feedback':
            text = self._p('text','')
            if text:
                fb = _load_feedback()
                fb.append({"time":time.strftime("%Y-%m-%d %H:%M:%S"),"text":text})
                _save_feedback(fb)
                return self._json({"status":"ok"})
            return self._json({"error":"缺少反馈内容"},400)
        
        # 需认证的接口
        key = self._get_key()
        if not key: return self._json({"error":"缺少 API Key"},401)
        valid, info = self._check_key(key)
        if not valid: return self._json({"error":"无效 API Key"},401)
        if self._check_limit(key): return self._json({"error":"今日额度已用完，升级专业版可解除限制"},429)
        
        if p == '/route':
            q = self._p('q')
            if not q: return self._json({"error":"缺少 q 参数"},400)
            self._record(key, 'route')
            return self._json(route(q))
        
        if p == '/recall':
            q = self._p('q')
            if not q: return self._json({"error":"缺少 q 参数"},400)
            self._record(key, 'recall')
            results = recall(q)
            return self._json({"total":len(results),"results":[{
                "direction":r.get("direction_name"),"key":r.get("key"),
                "value":(r.get("value","") or "")[:200],"relevance":r.get("relevance",0)} for r in results]})
        
        if p == '/usage':
            usage = _load_usage()
            keys = _load_keys()
            info = keys.get(key,{})
            today = time.strftime("%Y-%m-%d")
            used = usage.get(key,{}).get(today,0)
            limit = info.get("daily_limit",100)
            return self._json({"key":key,"plan":info.get("plan","free"),"today_usage":used,
                "daily_limit":limit if limit>0 else "不限量","remaining":(limit-used) if limit>0 else "不限量"})
        
        self._json({"error":"未知路径"},404)
    
    def do_POST(self):
        p = urlparse(self.path).path
        key = self._get_key()
        if not key: return self._json({"error":"缺少 API Key"},401)
        valid, info = self._check_key(key)
        if not valid: return self._json({"error":"无效 API Key"},401)
        if self._check_limit(key): return self._json({"error":"今日额度已用完"},429)
        
        if p == '/memorize':
            try:
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length',0))))
                memorize(body.get('key',''), body.get('value',''), body.get('category','center'))
                self._record(key, 'memorize')
                return self._json({"status":"ok","key":body.get('key','')})
            except Exception as e:
                return self._json({"error":str(e)},400)
        self._json({"error":"未知路径"},404)
    
    def log_message(self, *a): pass

def main():
    port = int(sys.argv[1]) if len(sys.argv)>1 else 9876
    print(f"\n  🌐 河图之脑 · 免费试用版")
    print(f"  ─────────────────────────")
    print(f"  试用页面: http://localhost:{port}")
    print(f"  获取 Key: http://localhost:{port}/api/trial")
    print(f"  路由 API: http://localhost:{port}/route?q=测试&key=你的Key")
    print(f"\n  按 Ctrl+C 停止\n")
    try:
        HTTPServer(('0.0.0.0', port), TrialServer).serve_forever()
    except KeyboardInterrupt:
        print("\n  服务已停止")

if __name__ == "__main__":
    main()
