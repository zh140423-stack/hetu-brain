#!/usr/bin/env python3
"""
河图之脑 · 产品后台 v2
修复: Token 统计逻辑 / 记忆编辑 / 路由测试 / 大脑状态
设计: 专业仪表盘风格
"""

import sys, os, json, io, contextlib, urllib.parse, time
sys.path.insert(0, os.path.dirname(__file__))
from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Thread

with contextlib.redirect_stdout(open(os.devnull, "w")):
    from brain import (
        route, recall, memorize, status as brain_status,
        DIRECTION_NAMES, TRIGRAMS, _load_strategies,
        load_memory, save_memory, cleanup_memory, auto_heal
    )

TRACK_FILE = os.path.join(os.path.dirname(__file__), "memory", "_tracking.json")

HTML = r'''<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>河图之脑 · 后台</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
*{margin:0;padding:0;box-sizing:border-box;font-family:-apple-system,'PingFang SC','Microsoft YaHei',sans-serif}
body{background:#f0f2f5;color:#1a1a2e;min-height:100vh}
/* ─── 顶栏 ─── */
.topbar{background:linear-gradient(135deg,#6c5ce7,#4834d4);padding:18px 32px;color:#fff;display:flex;align-items:center;justify-content:space-between}
.topbar h1{font-size:20px;font-weight:700;letter-spacing:.5px}
.topbar span{font-size:13px;opacity:.85}
.topbar .url{background:rgba(255,255,255,.15);padding:4px 12px;border-radius:6px;font-size:12px;font-family:monospace}
/* ─── 内容区 ─── */
.container{max-width:1200px;margin:0 auto;padding:20px}
/* ─── 统计卡片 ─── */
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin-bottom:20px}
.stat-card{background:#fff;border-radius:10px;padding:18px;box-shadow:0 1px 3px rgba(0,0,0,.08);border-top:3px solid #6c5ce7}
.stat-card .label{font-size:12px;color:#888;margin-bottom:4px}
.stat-card .value{font-size:26px;font-weight:700;color:#1a1a2e}
.stat-card .value.green{color:#00b894}
.stat-card .value.red{color:#d63031}
.stat-card .value.orange{color:#e17055}
.stat-card .value.purple{color:#6c5ce7}
.stat-card .sub{font-size:11px;color:#aaa;margin-top:2px}
.stat-card.green{border-top-color:#00b894}
.stat-card.red{border-top-color:#d63031}
.stat-card.orange{border-top-color:#e17055}
.stat-card.purple{border-top-color:#6c5ce7}
/* ─── 选项卡 ─── */
.tabs{display:flex;gap:0;margin-bottom:0;background:#fff;border-radius:10px 10px 0 0;overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,.06)}
.tab{padding:12px 24px;cursor:pointer;font-size:14px;color:#666;border-bottom:2px solid transparent;transition:.2s}
.tab:hover{color:#6c5ce7;background:#f8f7ff}
.tab.active{color:#6c5ce7;border-bottom-color:#6c5ce7;font-weight:600}
/* ─── 面板 ─── */
.panel{background:#fff;border-radius:0 0 10px 10px;padding:24px;box-shadow:0 1px 3px rgba(0,0,0,.06);margin-bottom:20px;display:none}
.panel.active{display:block}
.panel h2{font-size:16px;color:#1a1a2e;margin-bottom:16px;padding-bottom:10px;border-bottom:1px solid #f0f0f0}
/* ─── 图表容器 ─── */
.chart-wrap{height:260px;position:relative}
/* ─── 表格 ─── */
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;padding:10px 12px;background:#f8f9fa;color:#666;font-weight:600;border-bottom:2px solid #eee;font-size:12px}
td{padding:9px 12px;border-bottom:1px solid #f5f5f5}
tr:hover{background:#fafafa}
/* ─── 标记 ─── */
.tag{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:500}
.tag-north{background:#dbeafe;color:#2563eb}
.tag-south{background:#d1fae5;color:#059669}
.tag-east{background:#fef3c7;color:#d97706}
.tag-west{background:#fce7f3;color:#db2777}
.tag-center{background:#ede9fe;color:#7c3aed}
.tag-hit{background:#d1fae5;color:#059669}
.tag-miss{background:#fee2e2;color:#dc2626}
/* ─── 按钮 ─── */
.btn{padding:7px 18px;border-radius:6px;border:none;cursor:pointer;font-size:13px;transition:.15s;display:inline-flex;align-items:center;gap:4px}
.btn-primary{background:#6c5ce7;color:#fff}
.btn-primary:hover{background:#5a4bd1}
.btn-danger{background:#ef4444;color:#fff}
.btn-danger:hover{background:#dc2626}
.btn-success{background:#10b981;color:#fff}
.btn-success:hover{background:#059669}
.btn-sm{padding:4px 12px;font-size:12px}
.btn-ghost{background:transparent;color:#666;border:1px solid #ddd}
.btn-ghost:hover{background:#f5f5f5}
/* ─── 输入框 ─── */
input,textarea,select{width:100%;padding:8px 12px;border:1px solid #e0e0e0;border-radius:6px;font-size:13px;outline:none;transition:.2s}
input:focus,textarea:focus,select:focus{border-color:#6c5ce7;box-shadow:0 0 0 3px rgba(108,92,231,.1)}
textarea{resize:vertical;min-height:70px}
/* ─── 搜索框 ─── */
.search{padding:8px 14px;border:1px solid #e0e0e0;border-radius:8px;width:100%;font-size:13px;margin-bottom:14px}
.search:focus{border-color:#6c5ce7}
/* ─── 弹窗 ─── */
.modal{display:none;position:fixed;top:0;left:0;right:0;bottom:0;background:rgba(0,0,0,.4);z-index:100;align-items:center;justify-content:center}
.modal.show{display:flex}
.modal-inner{background:#fff;border-radius:14px;padding:28px;width:520px;max-width:92%;box-shadow:0 20px 60px rgba(0,0,0,.2)}
.modal-inner h2{font-size:18px;margin-bottom:16px;border:none;padding:0}
.modal-inner label{display:block;font-size:12px;color:#888;margin:12px 0 4px}
.modal-inner .row{display:flex;gap:12px;margin-top:16px;justify-content:flex-end}
/* ─── 提示 ─── */
.toast{position:fixed;bottom:24px;right:24px;padding:12px 28px;border-radius:8px;color:#fff;font-size:14px;z-index:999;display:none;animation:slideIn .3s;box-shadow:0 4px 12px rgba(0,0,0,.15)}
.toast.show{display:block}
.toast.ok{background:#10b981}
.toast.err{background:#ef4444}
@keyframes slideIn{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:translateY(0)}}
/* ─── 空状态 ─── */
.empty{text-align:center;padding:48px;color:#999;font-size:14px}
/* ─── 测试结果框 ─── */
.result-box{background:#1a1a2e;color:#e0e0e0;padding:14px;border-radius:8px;font-size:12px;font-family:monospace;white-space:pre-wrap;min-height:40px;margin-top:12px;overflow:auto;max-height:300px}
/* ─── 工具栏 ─── */
.toolbar{display:flex;gap:8px;margin-bottom:14px;flex-wrap:wrap;align-items:center}
.toolbar .spacer{flex:1}
@media(max-width:600px){.topbar{flex-direction:column;gap:8px;align-items:flex-start}.stats{grid-template-columns:1fr 1fr}}
</style>
</head>
<body>
<!-- 顶栏 -->
<div class="topbar">
  <div><h1>&#x2726; 河图之脑</h1><span>产品后台 v2 · 实时监控</span></div>
  <div class="url">http://localhost:9877</div>
</div>
<div class="container">
<!-- 统计卡片 -->
<div class="stats" id="stats"></div>
<!-- 选项卡 -->
<div class="tabs">
  <div class="tab active" onclick="switchTab('track')">Token 统计</div>
  <div class="tab" onclick="switchTab('memory')">记忆管理</div>
  <div class="tab" onclick="switchTab('route')">路由测试</div>
  <div class="tab" onclick="switchTab('status')">历史数据</div>
  <div class="tab" onclick="switchTab('history')">历史数据</div>
  <div class="tab" onclick="switchTab('status')">大脑状态</div>
</div>
<!-- Token 统计 -->
<div class="panel active" id="pnlTrack">
  <h2>&#x1F4CA; Token 节省趋势</h2>
  <div class="chart-wrap"><canvas id="chart"></canvas></div>
</div>
<!-- 记忆管理 -->
<div class="panel" id="pnlMemory">
  <div class="toolbar">
    <button class="btn btn-primary btn-sm" onclick="openModal()">+ 新增记忆</button>
    <input style="width:220px" class="search" placeholder="&#x1F50D; 搜索记忆..." oninput="filterMem(this.value)">
    <span class="spacer"></span>
    <span id="memCount" style="font-size:12px;color:#999"></span>
  </div>
  <div id="memTable"></div>
</div>
<!-- 路由测试 -->
<div class="panel" id="pnlRoute">
  <h2>&#x1F9E0; 测试路由 &amp; 召回</h2>
  <div style="display:flex;gap:8px;margin-bottom:12px">
    <input id="q" placeholder="输入你想测试的问题..." onkeydown="if(event.key==='Enter')testRoute()">
    <button class="btn btn-primary btn-sm" onclick="testRoute()">&#x1F504; 路由</button>
    <button class="btn btn-ghost btn-sm" onclick="testRecall()">&#x1F50D; 召回</button>
    <button class="btn btn-ghost btn-sm" onclick="document.getElementById('q').value=''">&#x274C; 清空</button>
  </div>
  <div class="result-box" id="result">&#x1F4AC; 输入问题后点击「路由」或「召回」测试</div>
</div>
<!-- 大脑状态 -->
<!-- 历史数据 -->
<div class="panel" id="pnlHistory">
  <h2>&#x1F4CA; 历史基准测试</h2>
  <div style="margin-bottom:20px">
    <h3 style="font-size:14px;color:#666;margin-bottom:8px">100 会话 — Token 节省趋势</h3>
    <div class="chart-wrap" style="height:220px"><canvas id="chartBench"></canvas></div>
  </div>
  <div style="margin-bottom:20px">
    <h3 style="font-size:14px;color:#666;margin-bottom:8px">市场对比 — 每100会话净节省</h3>
    <div class="chart-wrap" style="height:220px"><canvas id="chartMarket"></canvas></div>
  </div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px">
    <div>
      <h3 style="font-size:14px;color:#666;margin-bottom:8px">&#x26A1; 速度基准</h3>
      <div id="speedTable"></div>
    </div>
    <div>
      <h3 style="font-size:14px;color:#666;margin-bottom:8px">&#x1F4DC; 论文实验结论</h3>
      <div id="expList" style="font-size:13px;line-height:1.8"></div>
    </div>
  </div>
</div>
<div class="panel" id="pnlStatus">
  <h2>&#x1F9E0; 大脑状态报告</h2>
  <div class="result-box" id="statusText" style="background:#f8f9fa;color:#333;max-height:none;font-family:inherit">加载中...</div>
  <div class="toolbar" style="margin-top:14px">
    <button class="btn btn-danger btn-sm" onclick="runAction('cleanup')">&#x1F9F9; 清理冷记忆</button>
    <button class="btn btn-success btn-sm" onclick="runAction('heal')">&#x1F527; 自我修复</button>
    <button class="btn btn-ghost btn-sm" onclick="loadStatus()">&#x1F504; 刷新状态</button>
  </div>
</div>
</div>

<!-- 弹窗 -->
<div class="modal" id="modal">
  <div class="modal-inner">
    <h2 id="modalTitle">编辑记忆</h2>
    <label>方向</label>
    <select id="fDir">
      <option value="north">&#x1F30D; 北 — 长期事实</option>
      <option value="south">&#x1F4CB; 南 — 当前任务</option>
      <option value="east">&#x1F4A1; 东 — 模式归纳</option>
      <option value="west">&#x1F4DD; 西 — 行动记录</option>
      <option value="center">&#x1F9D0; 中 — 自我状态</option>
    </select>
    <label>关键词</label><input id="fKey" placeholder="例: 用户偏好_语言">
    <label>内容</label><textarea id="fVal" placeholder="记忆内容..."></textarea>
    <div class="row">
      <button class="btn btn-ghost" onclick="closeModal()">取消</button>
      <button class="btn btn-primary" onclick="saveMem()">保存</button>
    </div>
  </div>
</div>
<div class="toast" id="toast"></div>

<script>
let chart = null, editKey = null, editDir = null;

function $(id){return document.getElementById(id)}

function toast(msg,type='ok'){const t=$('toast');t.textContent=msg;t.className='toast show '+type;setTimeout(()=>t.classList.remove('show'),2800)}
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;')}

function switchTab(n){
  document.querySelectorAll('.tab').forEach(t=>t.classList.toggle('active',t.getAttribute('onclick').includes(n)));
  document.querySelectorAll('.panel').forEach(p=>p.classList.toggle('active',p.id==='pnl'+n.charAt(0).toUpperCase()+n.slice(1)));
  if(n==='track') setTimeout(loadStats,200); if(n==='history') setTimeout(loadHistory,200)
}

// ====== 加载统计数据 ======
async function loadStats(){
  try{
    const r=await fetch('/api/tracking'),d=await r.json();
    const statsHtml=[
      {label:'总调用次数',val:d.total_calls,cls:'',sub:''},
      {label:'净节省 Token',val:(d.net_savings>0?'+':'')+d.net_savings+'t',cls:d.net_savings>=0?'green':'red',sub:'记忆命中免重复推理'},
      {label:'消耗 Token',val:d.total_cost+'t',cls:'red',sub:'大脑调用开销'},
      {label:'命中率',val:d.hit_rate,cls:'green',sub:d.hits+'次命中 / '+d.misses+'次未中'},
      {label:'记忆条目',val:d.memory_count,cls:'purple',sub:'5个方向'},
      {label:'策略条数',val:d.strategy_count,cls:'orange',sub:'六十四卦'},
    ].map(s=>`<div class="stat-card ${s.cls}"><div class="label">${s.label}</div><div class="value ${s.cls}">${s.val}</div><div class="sub">${s.sub}</div></div>`).join('');
    $('stats').innerHTML=statsHtml;
    // 画图
    if(d.recent_calls&&d.recent_calls.length){
      const calls=d.recent_calls;
      const ctx=$('chart').getContext('2d');if(chart)chart.destroy();
      chart=new Chart(ctx,{
        type:'bar',
        data:{
          labels:calls.map((_,i)=>'#'+(i+1)),
          datasets:[{
            label:'净节省',
            data:calls.map(c=>c.net),
            backgroundColor:calls.map(c=>c.net>=0?'rgba(16,185,129,.7)':'rgba(239,68,68,.7)'),
            borderColor:calls.map(c=>c.net>=0?'#10b981':'#ef4444'),
            borderWidth:1,borderRadius:3
          }]
        },
        options:{
          responsive:true,maintainAspectRatio:false,
          plugins:{legend:{display:false}},
          scales:{
            x:{display:false},
            y:{ticks:{callback:v=>v+'t'}}
          }
        }
      });
    }
  }catch(e){}
}

// ====== 加载记忆 ======
async function loadMem(){
  try{
    const r=await fetch('/api/memories'),d=await r.json();
    const mems=d.memories||[];
    $('memCount').textContent='共 '+mems.length+' 条';
    if(!mems.length){$('memTable').innerHTML='<div class="empty">暂无记忆</div>';return}
    const dirNames={'north':'长期事实','south':'当前任务','east':'模式归纳','west':'行动记录','center':'自我状态'};
    $('memTable').innerHTML='<table><tr><th>方向</th><th>关键词</th><th>内容</th><th>访问</th><th>评分</th><th>操作</th></tr>'+
      mems.map(m=>{
        const dn=dirNames[m.direction]||m.direction;
        const v=(m.value||'').substring(0,70);
        return `<tr><td><span class="tag tag-${m.direction}">${dn}</span></td>`+
          `<td><strong>${esc(m.key)}</strong></td>`+
          `<td style="max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(m.value)}">${esc(v)}</td>`+
          `<td>${m.access||0}</td>`+
          `<td>${m.rating||0}</td>`+
          `<td><button class="btn btn-sm btn-primary" onclick="editMem('${esc(m.key)}','${m.direction}')">编辑</button> `+
          `<button class="btn btn-sm btn-ghost" onclick="delMem('${esc(m.key)}','${m.direction}')">删除</button> `+
          `<button class="btn btn-sm btn-success" onclick="fb('${esc(m.key)}','${m.direction}',1)">有用</button> `+
          `<button class="btn btn-sm btn-ghost" onclick="fb('${esc(m.key)}','${m.direction}',-1)">没用</button></td></tr>`
      }).join('')+'</table>';
  }catch(e){}
}

function filterMem(q){document.querySelectorAll('#memTable tr:not(:first-child)').forEach(r=>{r.style.display=r.textContent.includes(q)?'':'none'})}

// 弹窗
function openModal(){editKey=null;editDir=null;$('modalTitle').textContent='新增记忆';$('fKey').value='';$('fVal').value='';$('fDir').value='center';$('modal').classList.add('show')}
function closeModal(){$('modal').classList.remove('show')}

async function editMem(k,d){
  editKey=k;editDir=d;$('modalTitle').textContent='编辑记忆';$('fKey').value=k;$('fDir').value=d;
  const r=await fetch('/api/memories'),data=await r.json();
  const m=(data.memories||[]).find(x=>x.key===k&&x.direction===d);
  $('fVal').value=m?m.value||'':'';$('modal').classList.add('show');
}

async function saveMem(){
  const k=$('fKey').value.trim(),v=$('fVal').value.trim(),d=$('fDir').value;
  if(!k||!v){toast('关键词和内容不能为空','err');return}
  try{
    const r=await fetch('/api/memorize',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({key:k,value:v,category:d})});
    const j=await r.json();
    if(j.status==='ok'){toast('记忆已保存');closeModal();loadMem();loadStats()}
    else toast('保存失败','err');
  }catch(e){toast('保存失败','err')}
}

async function delMem(k,d){
  if(!confirm('确定删除 "'+k+'" ？'))return;
  try{const r=await fetch('/api/memory/delete?key='+encodeURIComponent(k)+'&dir='+encodeURIComponent(d));const j=await r.json();j.status==='ok'?(toast('已删除'),loadMem(),loadStats()):toast('删除失败','err')}
  catch(e){toast('删除失败','err')}
}

async function fb(k,d,r){
  try{await fetch('/api/feedback?key='+encodeURIComponent(k)+'&dir='+encodeURIComponent(d)+'&rating='+r);toast(r>0?'已标记有用':'已标记没用');loadMem()}
  catch(e){toast('反馈失败','err')}
}

// ====== 路由测试 ======
async function testRoute(){
  const q=$('q').value.trim();if(!q){toast('请输入问题','err');return}
  try{const r=await fetch('/api/route?q='+encodeURIComponent(q));$('result').textContent=JSON.stringify(await r.json(),null,2)}
  catch(e){$('result').textContent='错误: '+e}
}
async function testRecall(){
  const q=$('q').value.trim();if(!q){toast('请输入问题','err');return}
  try{const r=await fetch('/api/recall?q='+encodeURIComponent(q));$('result').textContent=JSON.stringify(await r.json(),null,2)}
  catch(e){$('result').textContent='错误: '+e}
}

// ====== 大脑状态 ======
async function loadStatus(){
  try{const r=await fetch('/api/status');const d=await r.json();$('statusText').textContent=d.status||'无状态'}
  catch(e){$('statusText').textContent='加载失败'}
}


// ====== 加载历史数据 ======
async function loadHistory(){
  try{
    const r=await fetch('/api/history'),d=await r.json();
    if(d.error) return;
    // 基准测试折线图
    (function(){
      const s=d.benchmark_sessions; if(!s)return;
      const ctx=document.getElementById('chartBench').getContext('2d');
      new Chart(ctx,{
        type:'line',
        data:{
          labels:s.sessions.map(x=>x+'次'),
          datasets:[
            {label:'纯语义匹配 v1',data:s.net_savings,borderColor:'#ef4444',backgroundColor:'rgba(239,68,68,.1)',fill:true,spanGaps:true},
            {label:'语义+中文 v2',data:s.net_savings_v2,borderColor:'#f59e0b',backgroundColor:'rgba(245,158,11,.1)',fill:true,spanGaps:true},
            {label:'混合召回 v3',data:s.net_savings_v3,borderColor:'#10b981',backgroundColor:'rgba(16,185,129,.1)',fill:true,spanGaps:true}
          ]
        },
        options:{
          responsive:true,maintainAspectRatio:false,
          plugins:{legend:{position:'bottom',labels:{boxWidth:12,font:{size:11}}}},
          scales:{
            x:{title:{display:true,text:'会话数'}},
            y:{title:{display:true,text:'净节省 Token'},ticks:{callback:v=>v+'t'}}
          }
        }
      });
    })();
    // 市场对比柱状图
    (function(){
      const m=d.market_comparison; if(!m)return;
      const ctx=document.getElementById('chartMarket').getContext('2d');
      new Chart(ctx,{
        type:'bar',
        data:{
          labels:m.solutions,
          datasets:[{
            label:'净节省 Token/100会话',
            data:m.net_savings,
            backgroundColor:m.net_savings.map(v=>v>=0?'rgba(16,185,129,.7)':'rgba(239,68,68,.7)'),
            borderColor:m.net_savings.map(v=>v>=0?'#10b981':'#ef4444'),
            borderWidth:1,borderRadius:4
          }]
        },
        options:{
          responsive:true,maintainAspectRatio:false,
          indexAxis:'y',
          plugins:{legend:{display:false}},
          scales:{
            x:{title:{display:true,text:'Token'},ticks:{callback:v=>v+'t'}},
            y:{}
          }
        }
      });
    })();
    // 速度表
    (function(){
      const sp=d.speed; if(!sp||!sp.metrics)return;
      document.getElementById('speedTable').innerHTML='<table><tr><th>操作</th><th>速度</th><th>说明</th></tr>'+
        sp.metrics.map(m=>'<tr><td>'+m.name+'</td><td><strong>'+m.value+'</strong></td><td style="color:#888">'+m.detail+'</td></tr>').join('')+'</table>';
    })();
    // 论文结论
    (function(){
      const ex=d.experiment_summary; if(!ex||!ex.items)return;
      document.getElementById('expList').innerHTML=ex.items.map(i=>'&#x2728; '+i).join('<br>');
    })();
  }catch(e){}
}
async function runAction(a){
  try{const r=await fetch('/api/'+a);const d=await r.json();
    if(a==='cleanup')toast('清理了 '+(d.removed||0)+' 条冷记忆');
    else toast((d.fixes||[]).length+' 项修复完成');
    loadStatus();loadMem();loadStats()
  }catch(e){toast('操作失败','err')}
}

// ====== 初始化 ======
loadStats();loadMem();loadStatus()
</script>
</body></html>'''

# ==================== 服务器 ====================

class Handler(BaseHTTPRequestHandler):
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
        return urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get(n, [default])[0]

    def _track(self):
        track = {"calls":[], "cumulative":{}}
        if os.path.exists(TRACK_FILE):
            try: track = json.load(open(TRACK_FILE,'r'))
            except: pass
        calls = track.get("calls", [])
        cum = track.get("cumulative", {})
        total = cum.get("total", 0)
        hits = cum.get("hits", 0)
        misses = cum.get("misses", 0)
        hit_rate = f"{hits/max(hits+misses,1)*100:.0f}%" if hits+misses else "0%"
        mem_count = sum(len(load_memory(d)["yang"]) for d in DIRECTION_NAMES)
        strat_count = len(_load_strategies()["strategies"])
        total_cost = sum(c.get("ot",0) for c in calls)
        total_saved = hits * 120
        net = total_saved - total_cost
        recent = calls[-50:]
        recent_calls = [{
            "time": c.get("t","")[-8:],
            "func": c.get("f","?"),
            "hit": c.get("hit",False),
            "cost": c.get("ot",0),
            "net": (120 if c.get("hit") else 0) - c.get("ot",0)
        } for c in recent]
        return {"total_calls":total,"total_cost":total_cost,"total_saved":total_saved,
                "net_savings":net,"hit_rate":hit_rate,"hits":hits,"misses":misses,
                "memory_count":mem_count,"strategy_count":strat_count,"recent_calls":recent_calls}

    def do_GET(self):
        p = self.path.split('?')[0]
        if p == '/': return self._html(HTML)
        if p == '/api/tracking': return self._json(self._track())
        if p == '/api/status':
            f = io.StringIO()
            with contextlib.redirect_stdout(f): brain_status()
            return self._json({"status": f.getvalue()[:3000]})
        if p == '/api/memories':
            mems = []
            for d in DIRECTION_NAMES:
                for e in load_memory(d)["yang"]:
                    mems.append({"direction":d,"direction_name":DIRECTION_NAMES[d],
                        "key":e.get("key",""),"value":e.get("value",""),
                        "time":e.get("time",""),"access":e.get("access_count",0),"rating":e.get("rating",0)})
            mems.sort(key=lambda x:x["time"],reverse=True)
            return self._json({"memories":mems})
        if p == '/api/route':
            q = self._p("q")
            if not q: return self._json({"error":"缺少 q 参数"},400)
            return self._json(route(q))
        if p == '/api/recall':
            q = self._p("q")
            if not q: return self._json({"error":"缺少 q 参数"},400)
            results = recall(q)
            return self._json({"total":len(results),"results":[{
                "direction":r.get("direction_name"),"key":r.get("key"),
                "value":(r.get("value","") or "")[:200],"relevance":r.get("relevance",0)} for r in results]})
        if p == '/api/memory/delete':
            key,dir_ = self._p("key"),self._p("dir")
            if not key: return self._json({"error":"缺少 key"},400)
            if dir_ in DIRECTION_NAMES:
                mem = load_memory(dir_)
                mem["yang"] = [e for e in mem["yang"] if e.get("key")!=key]
                save_memory(dir_,mem)
                return self._json({"status":"ok","key":key})
            return self._json({"error":"无效方向"},400)
        if p == '/api/feedback':
            k,d,r = self._p("key"),self._p("dir"),int(self._p("rating","0"))
            if k and d in DIRECTION_NAMES:
                mem = load_memory(d)
                for e in mem["yang"]:
                    if e.get("key")==k: e["rating"]=e.get("rating",0)+r; save_memory(d,mem); return self._json({"status":"ok","rating":e["rating"]})
            return self._json({"error":"未找到"},404)
        if p == '/api/cleanup': return self._json({"status":"ok","removed":cleanup_memory()})
        if p == '/api/heal': return self._json({"status":"ok","fixes":auto_heal()})
        if p == '/api/history':
            import json as _json
            hpath = os.path.join(os.path.dirname(__file__), "memory", "_history.json")
            if os.path.exists(hpath):
                try: return self._json(_json.load(open(hpath,'r',encoding='utf-8')))
                except: pass
            return self._json({"error":"no history"})
        if p == '/api/health': return self._json({"status":"ok","version":"0.2.0"})
        self._json({"error":"未知路径"},404)

    def do_POST(self):
        p = self.path.split('?')[0]
        if p == '/api/memorize':
            try:
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length',0))))
                memorize(body.get('key',''),body.get('value',''),body.get('category','center'))
                self._json({"status":"ok","key":body.get('key','')})
            except Exception as e: self._json({"error":str(e)},400)
        else: self._json({"error":"未知路径"},404)
    def log_message(self, *a): pass

def main():
    port = int(sys.argv[1]) if len(sys.argv)>1 else 9877
    try:
        r = route("健康检查")
        assert "primary" in r
        print(f"  ✅ 大脑就绪: {r['primary_name']}")
    except Exception as e:
        print(f"  ❌ 大脑异常: {e}")
        sys.exit(1)
    server = HTTPServer(('0.0.0.0',port), Handler)
    print(f"\n  🌐 河图后台: http://localhost:{port}\n")
    try: server.serve_forever()
    except KeyboardInterrupt: print("\n  服务已停止"); server.server_close()

if __name__ == "__main__":
    main()
