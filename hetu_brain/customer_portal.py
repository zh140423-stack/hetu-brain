#!/usr/bin/env python3
"""
河图之脑 · 客户自助门户
客户凭 API Key 登录，查看自己的用量统计
"""

import sys, os, json, time, hashlib, contextlib
sys.path.insert(0, os.path.dirname(__file__))
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

BRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
KEYS_FILE = os.path.join(BRAIN_DIR, "memory", "_api_keys.json")
USAGE_FILE = os.path.join(BRAIN_DIR, "memory", "_api_usage.json")

PORTAL_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>河图之脑 · 用量查询</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
*{margin:0;padding:0;box-sizing:border-box;font-family:-apple-system,'PingFang SC','Microsoft YaHei',sans-serif}
body{background:#f5f6fa;min-height:100vh;display:flex;align-items:center;justify-content:center}
/* ─── 登录页 ─── */
.login-page{width:100%;max-width:420px;padding:24px}
.login-card{background:#fff;border-radius:14px;padding:32px;box-shadow:0 2px 12px rgba(0,0,0,.08);text-align:center}
.login-card .logo{font-size:24px;color:#6c5ce7;font-weight:700;margin-bottom:4px}
.login-card .sub{font-size:13px;color:#999;margin-bottom:24px}
.login-card input{width:100%;padding:12px 16px;border:1px solid #e0e0e0;border-radius:8px;font-size:15px;text-align:center;outline:none;transition:.2s;margin-bottom:12px}
.login-card input:focus{border-color:#6c5ce7;box-shadow:0 0 0 3px rgba(108,92,231,.1)}
.login-card .btn{width:100%;padding:12px;background:#6c5ce7;color:#fff;border:none;border-radius:8px;font-size:15px;cursor:pointer;transition:.2s}
.login-card .btn:hover{background:#5a4bd1}
.login-card .error{color:#d63031;font-size:13px;margin-top:8px;display:none}
.login-card .hint{font-size:12px;color:#bbb;margin-top:16px}
/* ─── 仪表盘 ─── */
.dashboard{width:100%;max-width:800px;padding:24px;display:none}
.header{display:flex;justify-content:space-between;align-items:center;margin-bottom:24px}
.header .logo{font-size:20px;font-weight:700;color:#6c5ce7}
.header .logout{font-size:12px;color:#999;cursor:pointer;text-decoration:underline}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:14px;margin-bottom:20px}
.stat-card{background:#fff;border-radius:10px;padding:18px;box-shadow:0 1px 3px rgba(0,0,0,.06);text-align:center}
.stat-card .label{font-size:11px;color:#999;margin-bottom:4px}
.stat-card .value{font-size:26px;font-weight:700;color:#1a1a2e}
.stat-card .value.green{color:#00b894}
.stat-card .value.purple{color:#6c5ce7}
.stat-card .value.red{color:#d63031}
.stat-card .sub{font-size:11px;color:#bbb;margin-top:2px}
.card{background:#fff;border-radius:10px;padding:20px;box-shadow:0 1px 3px rgba(0,0,0,.06);margin-bottom:16px}
.card-title{font-size:14px;font-weight:600;margin-bottom:14px;color:#333}
.chart-wrap{height:200px}
.info-row{display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid #f5f5f5;font-size:13px}
.info-row .label{color:#888}
.info-row .val{font-weight:500;color:#333}
.key-display{font-family:monospace;font-size:13px;background:#f0f0f0;padding:8px 12px;border-radius:6px;word-break:break-all;margin-top:8px}
</style>
</head>
<body>

<!-- 登录页 -->
<div class="login-page" id="loginPage">
  <div class="login-card">
    <div class="logo">&#x2726; 河图之脑</div>
    <div class="sub">输入你的 API Key 查看用量</div>
    <input id="keyInput" placeholder="粘贴你的 API Key" onkeydown="if(event.key==='Enter')login()">
    <button class="btn" onclick="login()">&#x1F510; 查询用量</button>
    <div class="error" id="loginError">无效的 API Key，请检查后重试</div>
    <div class="hint">还没有 Key？试试免费版</div>
  </div>
</div>

<!-- 仪表盘 -->
<div class="dashboard" id="dashPage">
  <div class="header">
    <div class="logo">&#x2726; 河图之脑</div>
    <div class="logout" onclick="logout()">&#x2190; 退出</div>
  </div>
  <div class="stats" id="statsRow"></div>
  <div class="card">
    <div class="card-title">&#x1F4C8; 近7天用量趋势</div>
    <div class="chart-wrap"><canvas id="usageChart"></canvas></div>
  </div>
  <div class="card">
    <div class="card-title">&#x1F512; 账户信息</div>
    <div id="accountInfo"></div>
  </div>
</div>

<script>
let currentKey = '';
let chart = null;

function login(){
  const key = document.getElementById('keyInput').value.trim();
  if(!key){document.getElementById('loginError').style.display='block';return}
  fetch('/api/verify?key='+encodeURIComponent(key)).then(r=>r.json()).then(d=>{
    if(d.valid){
      document.getElementById('loginError').style.display='none';
      currentKey = key;
      loadDashboard(key);
    } else {
      document.getElementById('loginError').style.display='block';
    }
  }).catch(()=>{document.getElementById('loginError').style.display='block'});
}

function logout(){
  currentKey='';
  document.getElementById('dashPage').style.display='none';
  document.getElementById('loginPage').style.display='block';
  document.getElementById('keyInput').value='';
}

async function loadDashboard(key){
  const r=await fetch('/api/usage_detail?key='+encodeURIComponent(key));
  const d=await r.json();
  if(d.error){alert(d.error);return}
  
  document.getElementById('loginPage').style.display='none';
  document.getElementById('dashPage').style.display='block';
  
  // 统计卡片
  const limit = d.daily_limit || 100;
  const used = d.today_usage || 0;
  const remain = typeof limit === 'number' ? limit - used : '不限量';
  const pct = typeof limit === 'number' ? (used/limit*100).toFixed(0) : 0;
  
  let statsHtml = [
    {label:'今日已用',val:used+'次',cls:used>=limit?'red':'green',sub:'每日限额 '+limit+'次'},
    {label:'剩余额度',val:remain+(typeof remain==='number'?'次':''),cls:typeof remain==='number'&&remain<20?'red':'green',sub:'占比 '+pct+'%'},
    {label:'套餐',val:d.plan||'free',cls:'purple',sub:'免费版每天 '+limit+' 次'},
    {label:'累计调用',val:d.total_calls+'次',cls:'purple',sub:'自注册以来'},
  ].map(s=>'<div class="stat-card"><div class="label">'+s.label+'</div><div class="value '+s.cls+'">'+s.val+'</div><div class="sub">'+s.sub+'</div></div>').join('');
  document.getElementById('statsRow').innerHTML=statsHtml;
  
  // 用量趋势图
  if(d.trend && d.trend.length){
    setTimeout(()=>{
      const ctx=document.getElementById('usageChart').getContext('2d');
      if(chart)chart.destroy();
      const labels = d.trend.map(t=>t.date.substring(5));
      const data = d.trend.map(t=>t.count);
      chart=new Chart(ctx,{
        type:'line',
        data:{
          labels,
          datasets:[{
            label:'调用次数',
            data,
            borderColor:'#6c5ce7',
            backgroundColor:'rgba(108,92,231,.08)',
            fill:true,tension:.3,pointRadius:4
          }]
        },
        options:{
          responsive:true,maintainAspectRatio:false,
          plugins:{legend:{display:false}},
          scales:{y:{beginAtZero:true,ticks:{stepSize:1}}}
        }
      });
    },100);
  }
  
  // 账户信息
  const keyDisplay = key.substring(0,8)+'...'+key.substring(key.length-4);
  document.getElementById('accountInfo').innerHTML=
    '<div class="info-row"><span class="label">API Key</span><span class="val">'+keyDisplay+'</span></div>'+
    '<div class="info-row"><span class="label">套餐</span><span class="val" style="color:#6c5ce7">'+(d.plan||'free')+'</span></div>'+
    '<div class="info-row"><span class="label">每日限额</span><span class="val">'+(typeof limit==='number'?limit+'次':'不限量')+'</span></div>'+
    '<div class="info-row"><span class="label">注册时间</span><span class="val">'+(d.created||'?').substring(0,10)+'</span></div>'+
    '<div class="info-row"><span class="label">文档</span><span class="val"><a href="/docs" style="color:#6c5ce7">查看接入文档</a></span></div>';
}

// 默认检查 URL 参数
const urlKey = new URLSearchParams(window.location.search).get('key');
if(urlKey){document.getElementById('keyInput').value=urlKey;login()}
</script>
</body></html>"""

class PortalServer(BaseHTTPRequestHandler):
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

    def do_GET(self):
        p = urlparse(self.path).path
        
        if p == '/':
            return self._html(PORTAL_HTML)
        if p == '/docs':
            import urllib.request
            try:
                r = urllib.request.urlopen('http://localhost:9876/docs')
                return self._html(r.read().decode())
            except:
                return self._html('<h2>文档页面</h2><p>请访问 API 服务 (端口 9876) 查看完整文档</p>')
        
        # 验证 API Key
        if p == '/api/verify':
            key = self._p('key')
            keys = {}
            if os.path.exists(KEYS_FILE):
                try: keys = json.load(open(KEYS_FILE,'r'))
                except: pass
            valid = key in keys and keys[key].get("enabled", True)
            return self._json({"valid": valid})
        
        # 用量详情
        if p == '/api/usage_detail':
            key = self._p('key')
            keys = {}
            if os.path.exists(KEYS_FILE):
                try: keys = json.load(open(KEYS_FILE,'r'))
                except: pass
            if key not in keys:
                return self._json({"error":"无效 Key"},401)
            
            info = keys[key]
            usage = {}
            if os.path.exists(USAGE_FILE):
                try: usage = json.load(open(USAGE_FILE,'r'))
                except: pass
            
            today = time.strftime("%Y-%m-%d")
            key_usage = usage.get(key, {})
            today_used = key_usage.get(today, 0)
            total = sum(key_usage.values())
            limit = info.get("daily_limit", 100)
            
            # 7天趋势
            from datetime import datetime, timedelta
            trend = []
            for i in range(6, -1, -1):
                d = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
                trend.append({"date": d, "count": key_usage.get(d, 0)})
            
            return self._json({
                "key": key[:8]+'...'+key[-4:],
                "plan": info.get("plan","free"),
                "created": info.get("created",""),
                "daily_limit": limit,
                "today_usage": today_used,
                "remaining": limit - today_used if limit > 0 else "不限量",
                "total_calls": total,
                "trend": trend
            })
        
        self._json({"error":"未知路径"},404)
    
    def log_message(self, *a): pass

def main():
    port = int(sys.argv[1]) if len(sys.argv)>1 else 9878
    print(f"\n  🌐 客户自助门户: http://localhost:{port}")
    print(f"  客户输入 API Key 即可查看用量")
    print(f"")
    try:
        HTTPServer(('0.0.0.0', port), PortalServer).serve_forever()
    except KeyboardInterrupt:
        print("\n  服务已停止")

if __name__ == "__main__":
    main()
