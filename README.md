# NebulaOps-RAG: Agentic GraphRAG Gateway for Enterprise Operations

<p align="center">
  <b>English</b> | <a href="./README_zh.md">简体中文</a>
</p>

An engineering-focused **Agentic GraphRAG Gateway (`ops_gateway`)** built on top of [LightRAG](https://github.com/HKUDS/LightRAG) for microservice architecture governance, middleware compliance, and production incident troubleshooting.

This project addresses three practical bottlenecks when deploying native GraphRAG in production—**slow knowledge-graph indexing, high out-of-scope hallucination, and unnecessary latency/token overhead on simple or repeated queries**—through inference-pipeline tuning, Rerank integration, an independent FastAPI routing & caching gateway, graceful degradation, and a reproducible 20-question benchmark suite.

---

## System Architecture

```mermaid
flowchart TD
    User[SRE / Developer Query] --> GW[NebulaOps FastAPI Gateway :8000]
    GW --> Cache{QueryCache Hit?<br/>Redis / Local LRU+TTL}
    Cache -- Cache Hit 0ms --> Resp[JSON Response + Full Trace]
    Cache -- Cache Miss --> Router[Agentic Intent Router<br/>qwen3.8-flash + Rule Fallback]

    Router -- out_of_scope --> Guard[Domain Guardrail Refusal<br/>Zero RAG Cost]
    Guard --> Resp

    Router -- simple_fact --> Fast[Fast Lane: LightRAG naive Vector Search]
    Router -- complex_ops --> Slow[Slow Lane: LightRAG mix Graph + Vector + Rerank]

    Slow -- Timeout / Error Auto-Fallback --> Fast
    Fast --> Engine[(LightRAG Engine :9621<br/>NetworkX Graph + NanoVectorDB<br/>qwen3.7-text-rerank)]
    Slow --> Engine
    Engine --> WriteCache[Write Back to QueryCache]
    WriteCache --> Resp
```

---

## Knowledge Graph Showcase

![NebulaMall Enterprise Ops Knowledge Graph Showcase](docs/images/knowledge_graph_showcase.png)

---

## Key Engineering Highlights

1. **Indexing & Retrieval Pipeline Optimization (7.9× Indexing Speedup + Rerank)**
   - Identified and disabled redundant reasoning (`enable_thinking: false`) in `qwen3.8-flash`, reducing single-document graph indexing time from **190s to 24s (-87.4%, ~7.9× faster)** and indexing 5 interconnected ops documents (6,850 chars) in **51s**.
   - Integrated Aliyun Bailian `qwen3.7-text-rerank` via the Cohere-compatible endpoint to rerank retrieved graph context and text chunks under `mix` mode.

2. **Independent FastAPI Gateway (`ops_gateway/`)**
   - **Agentic 3-Way Intent Router (`router_agent.py`)**: Classifies queries into `simple_fact` (fast lane `naive`), `complex_ops` (slow lane `mix` + rerank), and `out_of_scope` (zero-retrieval refusal), backed by a deterministic keyword rule fallback if the router LLM times out or returns invalid JSON.
   - **Dual-Backend Query Cache (`cache.py`)**: Supports Redis for distributed caching and automatically degrades to a thread-safe in-memory LRU + TTL cache when Redis is unavailable, delivering **0ms** latency on repeated hot queries.
   - **Resilience & Slow-to-Fast Fallback (`rag_client.py`)**: Asynchronous `httpx` client with proxy-bypass (`trust_env=False`), retry control, and automatic fallback from `mix` to `naive` on upstream timeout or failure.
   - **End-to-End Observability (`app.py`)**: Every `/api/v1/ask` response returns a structured `trace` (intent, executed mode, router source, cache/degradation flags, and per-stage latency), complemented by `/api/v1/metrics`, `/api/v1/cache`, and `/health`.

3. **Reproducible Benchmark Suite (`scripts/eval_benchmark.py`)**
   - Constructed a 5-document interconnected enterprise ops knowledge base (`data/nebula_kb/`) and a 20-question evaluation benchmark (`data/eval_dataset_20.json`): 8 single-hop facts, 8 cross-document troubleshooting queries, and 4 out-of-scope prompts.
   - Explicitly disabled LightRAG's internal LLM cache (`ENABLE_LLM_CACHE=false`) and constrained chunk recall (`CHUNK_TOP_K=2`) during evaluation to prevent cross-run cache leakage and ensure fair baseline comparison.

---

## Quantitative Benchmark Results

### 1. Stage 1: Inference Tuning A/B Test (Same 976-char Document)

| Metric | Stage 0 Baseline (Thinking On, No Rerank) | Stage 1 Tuned (Thinking Off + Rerank) | Delta |
| :--- | :---: | :---: | :---: |
| Graph Indexing Time | 190s | **24s** | **-87.4% (7.9× faster)** |
| End-to-End Query Latency | 6.8s (incl. 2.88s thinking) | **5.1s** | **-25.0%** |
| Time to First Token (TTFT) | 1.1s | 1.9s | +0.8s (remote rerank call) |

![Stage 1 Indexing Speedup A/B Comparison](docs/images/stage1_indexing_ab.png)

![Stage 1 Query Latency A/B Comparison](docs/images/stage1_query_ab.png)

### 2. Stage 3: 20-Question Automated Benchmark (`ENABLE_LLM_CACHE=false`, `CHUNK_TOP_K=2`)

![Stage 3 Automated Benchmark Charts](docs/images/stage3_benchmark_charts.png)

| Strategy | Overall Fact Recall | Simple Fact Recall | Complex Ops Recall | Out-of-Scope Refusal | Avg Latency (ms) | P95 Latency (ms) | Upstream RAG Calls | Heavy Mix Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline A: Vector Only (`naive`)** | 95.0% | 100.0% | 100.0% | 75.0% | 4014.4 | 9066.7 | 20/20 | 0/20 |
| **Baseline B: Full Graph + Rerank (`mix`)** | 85.0% | 100.0% | 100.0% | 25.0% | 6449.1 | 13977.5 | 20/20 | 20/20 |
| **NebulaOps Gateway (Cold Start)** | **98.3%** | **100.0%** | 95.8% | **100.0%** | **6155.5** | 14292.6 | **16/20** | **8/20 (-60.0%)** |
| **NebulaOps Gateway + Cache (30-Req Hot Workload)** | **98.9%** | **100.0%** | 97.4% | **100.0%** | **4103.6 (-36.4%)** | 13685.9 | **16/30** | **8/30 (-73.3%)** |

**Key Takeaways:**
- **100.0% Intent Routing Accuracy (20/20)**: Zero misclassifications across all three categories, cutting heavy `mix` + rerank invocations by **60.0%** on cold traffic (**73.3%** under the 30-request hot-query workload).
- **Out-of-Scope Guardrail Eliminates Hallucinations**: Native `mix` answered 3 out of 4 irrelevant prompts (25.0% safe refusal). Pre-routing raised safe refusal to **100.0%** while cutting out-of-scope latency by **61.8%** (`3444.5ms` → `1316.5ms`) with zero downstream retrieval calls.
- **Latency & Cache Trade-offs**: Simple-fact latency dropped **22.3%** (`4375.3ms` → `3398.6ms`) compared to `mix`. Under a realistic 33.3% repeated-query workload, overall average latency dropped **36.4%** (`6449.1ms` → `4103.6ms`).
- **Identified Bottleneck & Next Step**: Serial LLM routing adds ~`0.9s–1.3s` per cold request (limiting cold-start overall latency gain to 4.6%). Replacing the remote LLM router with a local embedding/lightweight classifier is planned to compress routing overhead to `< 20ms`.

See [`docs/eval_report.md`](docs/eval_report.md) for per-question breakdowns and [`dev_log.md`](dev_log.md) for the full engineering and debugging log.

---

## Project Structure

```text
nebula-ops-rag/
├── ops_gateway/                  # Custom FastAPI Agentic Gateway
│   ├── app.py                    # Endpoints: /api/v1/ask, /metrics, /cache, /health
│   ├── router_agent.py           # 3-way LLM intent router + rule fallback
│   ├── rag_client.py             # Async LightRAG client (retries + slow-to-fast fallback)
│   ├── cache.py                  # Dual-backend cache (Redis / thread-safe local LRU+TTL)
│   └── config.py                 # Environment configuration loader
├── data/
│   ├── nebula_kb/                # 5 interconnected enterprise ops docs (arch/db/incidents/SOP/SLA)
│   └── eval_dataset_20.json      # 20-question multi-category benchmark dataset
├── scripts/
│   ├── test_gateway.py           # 4-path end-to-end verification script
│   └── eval_benchmark.py         # Automated ablation benchmark & report generator
├── docs/
│   ├── eval_report.md            # Generated benchmark report
│   ├── eval_results.json         # Raw per-question evaluation traces
│   └── images/                   # Visual benchmarks & knowledge graph showcases
├── dev_log.md                    # Stage 0–3 development & troubleshooting log
└── lightrag/                     # Underlying LightRAG retrieval & graph engine
```

---

## Quick Start

### 1. Prerequisites & Installation

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/). Configure `.env` in the repository root based on `env.example` (set your Aliyun Bailian / OpenAI-compatible API keys, plus `NO_PROXY=*` if running behind a local system proxy on Windows):

```powershell
uv sync --extra api
```

### 2. Start the LightRAG Engine (Port 9621)

```powershell
uv run lightrag-server
```

Open `http://127.0.0.1:9621/webui/` and upload the 5 Markdown files under `data/nebula_kb/` to build the knowledge graph.

### 3. Start the NebulaOps FastAPI Gateway (Port 8000)

```powershell
uv run python -m ops_gateway.app
```

Interactive Swagger API documentation is available at `http://127.0.0.1:8000/docs`.

### 4. Run End-to-End Verification & 20-Question Benchmark

```powershell
# Verify all 4 paths (out-of-scope refusal, fast lane, slow lane, cache hit)
uv run python scripts/test_gateway.py

# Run full 20-question ablation benchmark (generates docs/eval_report.md)
uv run python scripts/eval_benchmark.py
```

---

## Acknowledgements

Built upon the open-source [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG) framework for knowledge graph construction and hybrid retrieval.
