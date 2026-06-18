#!/usr/bin/env python3
"""
Hetu Brain HTTP API Server

替代 MCP 的轻量 HTTP 接口。
任何 AI 客户端都可以通过 HTTP 调用大脑。
零依赖，纯 Python stdlib。

用法:
  python3 api_server.py [端口号]     # 默认 9876
  curl http://localhost:9876/route?q=测试
  
API:
  GET  /route?q=<查询>&ctx=<上下文>  → 路由决策
  GET  /recall?q=<查询>              → 记忆召回
  POST /memorize                     → 存入记忆 (JSON body)
  GET  /status                       → 大脑状态
  GET  /health                       → 健康检查
"""

import sys, os, json, io, contextlib, urllib.parse
sys.path.insert(0, os.path.dirname(__file__))

from http.server import HTTPServer, BaseHTTPRequestHandler
from brain import route, recall, memorize, status as brain_status


class BrainAPI(BaseHTTPRequestHandler):
    """大脑 HTTP API 处理器"""
    
    def _send_json(self, data, status=200):
        """发送 JSON 响应"""
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        body = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.wfile.write(body)
    
    def _get_query_param(self):
        """从 URL 中提取 q 参数"""
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)
        return params.get('q', [''])[0]
    
    def do_GET(self):
        path = self.path.split('?')[0]
        
        if path == '/route':
            q = self._get_query_param()
            if not q:
                self._send_json({"error": "缺少 q 参数"}, 400)
                return
            result = route(q)
            self._send_json({
                "mode": result["primary_name"],
                "analysis": result["mode"],
                "confidence": result["confidence"],
                "speed": "fast"
            })
        
        elif path == '/recall':
            q = self._get_query_param()
            if not q:
                self._send_json({"error": "缺少 q 参数"}, 400)
                return
            results = recall(q)
            self._send_json({
                "total": len(results),
                "results": [{
                    "direction": r.get("direction_name"),
                    "key": r.get("key"),
                    "value": r.get("value", "")[:200],
                    "relevance": r.get("relevance", 0)
                } for r in results]
            })
        
        elif path == '/status':
            f = io.StringIO()
            with contextlib.redirect_stdout(f):
                brain_status()
            self._send_json({"status": f.getvalue()[:1000]})
        
        elif path == '/health':
            self._send_json({"status": "ok", "version": "0.1.0"})
        
        else:
            self._send_json({"error": "未知路径"}, 404)
    
    def do_POST(self):
        path = self.path.split('?')[0]
        
        if path == '/memorize':
            try:
                length = int(self.headers.get('Content-Length', 0))
                body = json.loads(self.rfile.read(length))
                key = body.get('key', '')
                value = body.get('value', '')
                category = body.get('category', 'center')
                memorize(key, value, category)
                self._send_json({"status": "ok", "key": key})
            except Exception as e:
                self._send_json({"error": str(e)}, 400)
        else:
            self._send_json({"error": "未知路径"}, 404)
    
    def log_message(self, format, *args):
        """不输出日志（保持安静）"""
        pass


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9876
    
    # 启动前先验证大脑正常
    try:
        r = route("健康检查")
        assert "primary" in r
        print(f"  大脑就绪: {r['primary_name']}({r['mode']})")
    except Exception as e:
        print(f"  ❌ 大脑异常: {e}")
        sys.exit(1)
    
    server = HTTPServer(('0.0.0.0', port), BrainAPI)
    print(f"")
    print(f"  Hetu Brain API Server")
    print(f"  ─────────────────────")
    print(f"  地址: http://localhost:{port}")
    print(f"  路由: curl http://localhost:{port}/route?q=测试")
    print(f"  召回: curl http://localhost:{port}/recall?q=记忆")
    print(f"  记忆: curl -X POST http://localhost:{port}/memorize \\")
    print(f"        -H 'Content-Type: application/json' \\")
    print(f"        -d '{{\"key\":\"x\",\"value\":\"y\"}}'")
    print(f"  健康: curl http://localhost:{port}/health")
    print(f"")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  服务已停止")
        server.server_close()

if __name__ == "__main__":
    main()
