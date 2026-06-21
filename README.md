# 河图之脑 (Hetu Brain)

**I Ching × MCP: A philosophical cognitive engine for AI agents.**

河图之脑是一个基于《周易》八卦哲学构建的认知路由与记忆引擎。  
它通过 MCP (Model Context Protocol) 为任何 AI agent 提供八卦模式路由、长期语义记忆和自进化能力。

> ⚡ 零外部依赖 · 纯 CPU 运行 · MCP 原生 · 即插即用

---

## Why Hetu Brain?

Most AI tools treat every problem the same way.  
Hetu Brain doesn't.

It uses the 8-trigram (八卦) cognitive framework to classify every query into a distinct reasoning mode, then routes it through a 64-hexagram network with 五行 (Five Elements) propagation — a decision architecture **no one else has**.

| Trigram | Mode | Best for |
|---------|------|----------|
| 乾 (qian) | Creation | Writing, designing, generating |
| 兑 (dui) | Expression | Explaining, teaching, communicating |
| 离 (li) | Analysis | Evaluating, debugging, comparing |
| 震 (zhen) | Action | Deploying, running, executing |
| 巽 (xun) | Learning | Studying, adapting, researching |
| 坎 (kan) | Risk | Security, auditing, troubleshooting |
| 艮 (gen) | Focus | Deep debugging, pinpointing, tracing |
| 坤 (kun) | Synthesis | Summarizing, integrating, coordinating |

---

## Features

### 🧠 I Ching Reasoning Router
- **8 cognitive modes** mapped to the 8 trigrams of the I Ching
- **64-hexagram activation network** with 五行 (generate/overcome) propagation
- **BGE semantic encoding**: understands meaning, not just keywords
- **Fast path**: keyword matching in 3ms for known patterns

### 💾 Structured Long-Term Memory
- **5-directional memory**: facts, tasks, patterns, actions, state
- **BGE semantic retrieval**: cross-session recall
- **Auto-merge**: similar memories automatically combined
- **Cold memory cleanup**: forget what's not used

### 🔌 MCP Native
- Works with any MCP-capable agent: **Claude Desktop, Cursor, VS Code, Codex**
- Tools: `he_route`, `he_recall`, `he_memorize`, `he_status`, `he_track`
- Zero config: plug and route

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/your-username/hetu-brain
cd hetu-brain/hetu_brain
pip install -r ../requirements.txt

# 2. Route a query
python3 brain.py route '帮我分析这个代码的安全漏洞'

# 3. Store a memory
python3 brain.py memorize '项目架构' '使用FastAPI+PostgreSQL，部署在AWS' --cat north

# 4. Recall related memories
python3 brain.py recall '项目部署'

# 5. Learn from feedback
python3 brain.py learn '路由:服务器故障应映射到震(行动/突破)' good
```

### As an MCP Server

```json
{
  "mcpServers": {
    "hetu_brain": {
      "command": "python3",
      "args": ["/path/to/hetu_brain/mcp_server.py"],
      "startup_timeout_sec": 120
    }
  }
}
```

Then in any MCP client:

```
/he_route 分析这个神经网络架构
/he_recall 我们之前讨论过的部署方案
/he_memorize 用户说这个功能很重要 --cat south
/he_status
```

---

## Architecture

```
Query → [BGE Encoding] → [64-Hexagram Network] → [Routing Decision]
          ↕                    ↕
    8 trigram vectors     Five Elements (generate/overcome)
          ↕
    [5-Direction Memory] → semantic recall
```

The stack is deliberately **flat and shallow** — one Python file does routing, memory, learning, and MCP. No Docker, no GPU, no API keys.

---

## Project Structure

```
hetu_brain/
├── brain.py              # Core: routing + memory + learning + CLI
├── zhouyi_router.py      # 64-hexagram network + Five Elements propagation
├── mcp_server.py         # MCP protocol adapter (stdio transport)
├── he_embedder.py        # BGE embedding wrapper (384-dim, CPU)
└── memory/               # Persistent memory store (5 × yang/yin JSON)
    ├── north.json        # Long-term facts
    ├── south.json        # Current tasks
    ├── east.json         # Patterns & insights
    ├── west.json         # Action logs
    └── center.json       # Self state
```

---

## Use Cases

| Use Case | How Hetu Brain Helps |
|----------|---------------------|
| **AI agent memory** | Give your Claude/Cursor/GPT agent persistent, structured memory across sessions |
| **Cognitive router** | Route queries to the right reasoning mode before sending to an LLM |
| **Philosophical UX** | Build apps where I Ching philosophy drives the decision logic |
| **Research** | Explore 64-hexagram + Five Elements as a computational framework |

---

## Why Not Just Use GPT?

| Feature | GPT/Claude | Hetu Brain |
|---------|-----------|------------|
| Reasoning mode | Same mode for every query | 8 distinct modes (trigrams) |
| Memory | Session-only (or manual) | Persistent, auto-merged, 5-directional |
| Philosophy | None | Full I Ching architecture |
| MCP native | No (requires custom wrapper) | Yes, built-in |
| Local/offline | No | Yes (CPU only, no GPU) |
| Lock-in | High (API key, cloud) | Zero (open source, local) |

---

## Roadmap

- [x] BGE-enhanced routing (85% semantic, 15% keyword)
- [x] 64-hexagram network with 五行 propagation
- [x] MCP server (he_route / he_recall / he_memorize)
- [ ] SaaS backend (Stripe, user auth, hosted API)
- [ ] Feedback loop (user corrections → weight adjustment)
- [ ] English keyword expansion
- [ ] Codex plugin marketplace entry
- [ ] VSCode extension

---

## License

MIT — free to use, fork, and embed.

---

*Built from the I Ching, not as a wrapper for a wrapper.*
