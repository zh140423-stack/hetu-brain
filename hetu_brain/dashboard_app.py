#!/usr/bin/env python3
"""河图之脑 · 产品后台 v3 — Flask + Bootstrap 5"""

import sys, os, json, io, contextlib
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, jsonify, request, render_template
from datetime import datetime, timedelta

with contextlib.redirect_stdout(open(os.devnull, "w")):
    from brain import (
        route, recall, memorize, status as brain_status,
        DIRECTION_NAMES, _load_strategies,
        load_memory, save_memory, cleanup_memory, auto_heal
    )

app = Flask(__name__)
BRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
TRACK_FILE = os.path.join(BRAIN_DIR, "memory", "_tracking.json")
HISTORY_FILE = os.path.join(BRAIN_DIR, "memory", "_history.json")

# ====== 跟踪数据（修复逻辑） ======
def _tracking():
    track = {"calls":[], "cumulative":{}}
    if os.path.exists(TRACK_FILE):
        try: track = json.load(open(TRACK_FILE,'r'))
        except: pass
    calls = track.get("calls",[])
    cum = track.get("cumulative",{})
    total = cum.get("total",0)
    hits = cum.get("hits",0)
    misses = cum.get("misses",0)
    hit_rate = f"{hits/max(hits+misses,1)*100:.0f}%" if hits+misses else "0%"
    mem_count = sum(len(load_memory(d)["yang"]) for d in DIRECTION_NAMES)
    strat_count = len(_load_strategies()["strategies"])
    total_cost = sum(c.get("ot",0) for c in calls)

    # 修复: 用 c.get("hit") 判断是否命中，不是用索引
    total_saved = sum(120 for c in calls if c.get("hit"))
    net = total_saved - total_cost

    recent = calls[-50:]
    recent_calls = [{
        "time": c.get("t","")[-8:],
        "func": c.get("f","?"),
        "hit": c.get("hit",False),
        "cost": c.get("ot",0),
        "net": (120 if c.get("hit") else 0) - c.get("ot",0)
    } for c in recent]

    return {
        "total_calls":total,"total_cost":total_cost,"total_saved":total_saved,
        "net_savings":net,"hit_rate":hit_rate,"hits":hits,"misses":misses,
        "memory_count":mem_count,"strategy_count":strat_count,"recent_calls":recent_calls
    }

# ====== 路由 ======
@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/api/tracking')
def api_tracking():
    return jsonify(_tracking())

@app.route('/api/history')
def api_history():
    if os.path.exists(HISTORY_FILE):
        try: return jsonify(json.load(open(HISTORY_FILE,'r',encoding='utf-8')))
        except: pass
    return jsonify({"error":"no history"})

@app.route('/api/memories')
def api_memories():
    mems = []
    for d in DIRECTION_NAMES:
        for e in load_memory(d)["yang"]:
            mems.append({
                "direction":d,"direction_name":DIRECTION_NAMES[d],
                "key":e.get("key",""),"value":e.get("value",""),
                "time":e.get("time",""),"access":e.get("access_count",0),"rating":e.get("rating",0)
            })
    mems.sort(key=lambda x:x["time"],reverse=True)
    return jsonify({"memories":mems})

@app.route('/api/memorize', methods=['POST'])
def api_memorize():
    try:
        data = request.get_json(force=True)
        memorize(data.get('key',''), data.get('value',''), data.get('category','center'))
        return jsonify({"status":"ok","key":data.get('key','')})
    except Exception as e:
        return jsonify({"error":str(e)}), 400

@app.route('/api/memory/delete')
def api_memory_delete():
    key = request.args.get('key','')
    dir_ = request.args.get('dir','')
    if not key: return jsonify({"error":"缺少 key"}), 400
    if dir_ not in DIRECTION_NAMES: return jsonify({"error":"无效方向"}), 400
    mem = load_memory(dir_)
    mem["yang"] = [e for e in mem["yang"] if e.get("key") != key]
    save_memory(dir_, mem)
    return jsonify({"status":"ok","key":key})

@app.route('/api/feedback')
def api_feedback():
    k,d,r = request.args.get('key',''), request.args.get('dir',''), int(request.args.get('rating','0'))
    if k and d in DIRECTION_NAMES:
        mem = load_memory(d)
        for e in mem["yang"]:
            if e.get("key") == k:
                e["rating"] = e.get("rating",0) + r
                save_memory(d,mem)
                return jsonify({"status":"ok","rating":e["rating"]})
    return jsonify({"error":"未找到"}), 404

@app.route('/api/route')
def api_route():
    q = request.args.get('q','')
    if not q: return jsonify({"error":"缺少 q 参数"}), 400
    return jsonify(route(q))

@app.route('/api/recall')
def api_recall():
    q = request.args.get('q','')
    if not q: return jsonify({"error":"缺少 q 参数"}), 400
    results = recall(q)
    return jsonify({
        "total":len(results),
        "results":[{"direction":r.get("direction_name"),"key":r.get("key"),
            "value":(r.get("value","") or "")[:200],"relevance":r.get("relevance",0)} for r in results]
    })

@app.route('/api/status')
def api_status():
    f = io.StringIO()
    with contextlib.redirect_stdout(f): brain_status()
    return jsonify({"status":f.getvalue()[:3000]})

@app.route('/api/cleanup')
def api_cleanup():
    return jsonify({"status":"ok","removed":cleanup_memory()})

@app.route('/api/heal')
def api_heal():
    return jsonify({"status":"ok","fixes":auto_heal()})

@app.route('/api/health')
@app.route('/api/customers')
def api_customers():
    '''返回客户列表 + 用量'''
    keys = {}
    kpath = os.path.join(BRAIN_DIR, "memory", "_api_keys.json")
    if os.path.exists(kpath):
        try: keys = json.load(open(kpath,'r'))
        except: pass
    
    usage = {}
    upath = os.path.join(BRAIN_DIR, "memory", "_api_usage.json")
    if os.path.exists(upath):
        try: usage = json.load(open(upath,'r'))
        except: pass
    
    today = datetime.now().strftime("%Y-%m-%d")
    customers = []
    total_calls_today = 0
    active_today = 0
    
    for k, info in keys.items():
        daily = usage.get(k, {}).get(today, 0)
        total = sum(usage.get(k, {}).values()) if k in usage else 0
        total_calls_today += daily
        if daily > 0: active_today += 1
        customers.append({
            "key": k[:8] + "..." + k[-4:],
            "owner": info.get("owner","?"),
            "plan": info.get("plan","free"),
            "created": info.get("created","?"),
            "today": daily,
            "total": total,
            "enabled": info.get("enabled",True)
        })
    
    # 7天趋势
    trend = {}
    from datetime import timedelta
    for i in range(7):
        d = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
        total_d = sum(usage.get(k,{}).get(d,0) for k in keys)
        trend[d] = total_d
    
    return jsonify({
        "total_keys": len(keys),
        "active_today": active_today,
        "total_calls_today": total_calls_today,
        "total_calls_all": sum(sum(u.values()) for u in usage.values()),
        "trend": dict(sorted(trend.items())),
        "customers": sorted(customers, key=lambda x: x["total"], reverse=True)
    })

@app.route('/api/feedback')
def api_feedback_list():
    fpath = os.path.join(BRAIN_DIR, "memory", "_feedback.json")
    if os.path.exists(fpath):
        try: return jsonify(json.load(open(fpath,'r',encoding='utf-8')))
        except: pass
    return jsonify([])
def api_health():
    return jsonify({"status":"ok","version":"0.3.0","framework":"Flask+Bootstrap5"})

if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9877
    try:
        r = route("健康检查")
        print(f"  ✅ 大脑就绪: {r['primary_name']}")
    except Exception as e:
        print(f"  ❌ 大脑异常: {e}")
        sys.exit(1)
    print(f"\n  🌐 河图后台: http://localhost:{port}  (Flask + Bootstrap 5)\n")
    app.run(host='0.0.0.0', port=port, debug=False)
