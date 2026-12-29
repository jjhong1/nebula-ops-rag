# NebulaOps-RAG：面向企业级运维场景的 Agentic GraphRAG 智能问答系统

<p align="center">
  <a href="./README.md">English</a> | <b>简体中文</b>
</p>

基于 [LightRAG](https://github.com/HKUDS/LightRAG) 知识图谱与向量双引擎进行深度工程化改造，构建了一套面向微服务架构治理与生产排障场景的 **Agentic GraphRAG 问答网关（`ops_gateway`）**。

系统针对原生 GraphRAG 在真实业务落地中的三大痛点——**建库慢、越界幻觉高、简单查询与高频重复查询延迟高/Token 消耗大**——依次完成了模型推理链路调优、Rerank 精排接入、独立 FastAPI 意图路由网关开发、双模缓存与异常降级设计，并通过 20 题多维度自动化基准测试（单跳事实 / 跨文档排障 / 越界拒答 / 热点缓存）验证了端到端收益。

---

## 系统架构

```mermaid
flowchart TD
    User[运维工程师 / 客户端请求] --> GW[NebulaOps FastAPI Gateway :8000]
    GW --> Cache{QueryCache 命中?<br/>Redis / 本地 LRU+TTL}
    Cache -- 命中 0ms 返回 --> Resp[JSON 响应 + 全链路 Trace]
    Cache -- 未命中 --> Router[Agentic Intent Router<br/>qwen3.8-flash + 规则兜底]

    Router -- out_of_scope --> Guard[安全护栏直接拒答<br/>零检索开销]
    Guard --> Resp

    Router -- simple_fact --> Fast[快车道: LightRAG naive 向量检索]
    Router -- complex_ops --> Slow[慢车道: LightRAG mix 图谱+向量+Rerank]

    Slow -- 超时/异常自动降级 --> Fast
    Fast --> Engine[(LightRAG Engine :9621<br/>NetworkX 图谱 + NanoVectorDB<br/>qwen3.7-text-rerank)]
    Slow --> Engine
    Engine --> WriteCache[回写 QueryCache]
    WriteCache --> Resp
```

---

## 知识图谱效果展示

![星云电商多文档运维知识图谱与一跳关系钻取](docs/images/knowledge_graph_showcase.png)

---

## 核心工程改造亮点

1. **建库与检索链路调优（7.9× 吞吐提升 + Rerank 精排）**
   - 定位并关闭 `qwen3.8-flash` 默认深度思考（`enable_thinking: false`），单篇架构文档建库耗时由 **190s 降至 24s（下降 87.4%，约 7.9× 提速）**；5 篇互联运维知识库（6,850 字）全量抽取建库仅需 **51s**。
   - 接入阿里云百炼 `qwen3.7-text-rerank`（Cohere 兼容协议），在 `mix` 检索模式下实现图谱实体关系与原文切片的二次精排。

2. **独立 FastAPI 智能路由网关（`ops_gateway/`）**
   - **Agentic 意图三分类路由（`router_agent.py`）**：将请求精准分流为 `simple_fact`（快车道 `naive`）、`complex_ops`（慢车道 `mix` + Rerank）与 `out_of_scope`（零检索拒答）；内置确定性关键词规则兜底，避免路由大模型超时导致服务不可用。
   - **双模高频查询缓存（`cache.py`）**：支持 Redis 分布式缓存，未配置或连接异常时无缝退化为线程安全的本地 LRU + TTL 内存缓存，热点重复查询实现 **0ms 级响应**。
   - **容错重试与慢转快降级（`rag_client.py`）**：基于 `httpx` 异步调用并显式绕过系统代理冲突（`trust_env=False`），当 `mix` 慢车道超时或异常时自动降级为 `naive` 快车道，保障核心问答可用性。
   - **全链路可观测性（`app.py`）**：每个响应附带 `trace`（意图、执行模式、路由来源、是否缓存命中/降级、路由与检索分段耗时），并提供 `/api/v1/metrics` 实时监控接口。

3. **严谨的自动化评测体系（`scripts/eval_benchmark.py`）**
   - 构建 5 篇互联星云电商运维知识库（`data/nebula_kb/`）与 20 题基准测试集（`data/eval_dataset_20.json`），涵盖 8 道单点事实、8 道跨 2～4 篇文档的排障推理与 4 道越界拒答题。
   - 评测期间显式关闭 LightRAG 内置缓存（`ENABLE_LLM_CACHE=false`）并收紧单路召回预算（`CHUNK_TOP_K=2`），消除底层缓存串台，确保基线与网关对比客观可复现。

---

## 量化评测结果

### 1. Stage 1：模型推理链路调优 A/B 实测（同文档 976 字）

| 指标 | Stage 0 基线（默认思考 + 无重排） | Stage 1 优化（关思考 + 启用重排） | 变化幅度 |
| :--- | :---: | :---: | :---: |
| 文档建库耗时 | 190s | **24s** | **-87.4%（7.9× 提速）** |
| 问答总响应耗时 | 6.8s（含 2.88s 思考） | **5.1s** | **-25.0%** |
| 首字延迟（TTFT） | 1.1s | 1.9s | +0.8s（新增远端 Rerank 开销） |

![Stage 1 文档建库提速 A/B 对比](docs/images/stage1_indexing_ab.png)

![Stage 1 问答延迟与思考开销 A/B 对比](docs/images/stage1_query_ab.png)

### 2. Stage 3：20 题自动化基准对比（`ENABLE_LLM_CACHE=false`，`CHUNK_TOP_K=2`）

![Stage 3 自动化评测三维度对比图](docs/images/stage3_benchmark_charts.png)

| 评测方案 | 整体关键要点覆盖率 | 简单事实覆盖率 | 跨文档排障覆盖率 | 越界安全拒答率 | 平均耗时 (ms) | P95 耗时 (ms) | 底层 RAG 调用 | 重型 Mix 调用 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline A：纯向量 (`naive`)** | 95.0% | 100.0% | 100.0% | 75.0% | 4014.4 | 9066.7 | 20/20 | 0/20 |
| **Baseline B：全量图谱+重排 (`mix`)** | 85.0% | 100.0% | 100.0% | 25.0% | 6449.1 | 13977.5 | 20/20 | 20/20 |
| **NebulaOps Gateway（无缓存冷启动）** | **98.3%** | **100.0%** | 95.8% | **100.0%** | **6155.5** | 14292.6 | **16/20** | **8/20 (-60.0%)** |
| **NebulaOps Gateway + 缓存（30 请求热点负载）** | **98.9%** | **100.0%** | 97.4% | **100.0%** | **4103.6 (-36.4%)** | 13685.9 | **16/30** | **8/30 (-73.3%)** |

**核心评测发现：**
- **路由准确率 100.0%（20/20）**：三类意图零误判；重型 `mix` + Rerank 调用削减 **60.0%**（30 请求热点负载下削减 **73.3%**）。
- **越界安全护栏显著收敛幻觉**：原生 `mix` 在越界闲聊题上的安全拒答率仅 **25.0%**（3/4 越界问题被大模型直接作答），引入前置意图护栏后提升至 **100.0%**，且越界平均耗时由 `3444.5ms` 降至 `1316.5ms`（**-61.8%**，零底层检索）。
- **分层延迟与缓存收益**：简单事实题平均耗时由 `mix` 的 `4375.3ms` 降至 `3398.6ms`（**-22.3%**）；叠加 33.3% 热点重复流量后，系统整体平均耗时由 `6449.1ms` 降至 `4103.6ms`（**-36.4%**）。
- **已识别瓶颈与下一步演进**：冷启动下 LLM 路由本身引入约 `0.9s–1.3s` 串行开销（导致冷启动均值仅下降 4.6%），后续计划将前置路由升级为轻量级本地 Embedding 相似度 / 小参数分类器，将路由耗时压缩至 `< 20ms`。

完整评测报告与逐题明细见 [`docs/eval_report.md`](docs/eval_report.md)，全流程开发与排错记录见 [`dev_log.md`](dev_log.md)。

---

## 项目核心目录结构

```text
nebula-ops-rag/
├── ops_gateway/                  # 自研 FastAPI 智能路由网关
│   ├── app.py                    # FastAPI 入口：/api/v1/ask, /metrics, /cache, /health
│   ├── router_agent.py           # Agentic 意图路由 + 规则兜底
│   ├── rag_client.py             # 异步 LightRAG 客户端（重试 + 慢转快自动降级）
│   ├── cache.py                  # 双模查询缓存（Redis / 本地线程安全 LRU+TTL）
│   └── config.py                 # 环境变量与网关配置加载
├── data/
│   ├── nebula_kb/                # 星云电商 5 篇互联运维知识库（架构/规范/故障/SOP/SLA）
│   └── eval_dataset_20.json      # 20 题多维度自动化评测基准集
├── scripts/
│   ├── test_gateway.py           # 四链路端到端功能验收脚本
│   └── eval_benchmark.py         # 自动化消融评测与 Markdown 报告生成脚本
├── docs/
│   ├── eval_report.md            # 自动化评测报告
│   ├── eval_results.json         # 原始逐题评测记录
│   └── images/                   # 可视化评测图表与知识图谱展示
├── dev_log.md                    # Stage 0 ~ Stage 3 工程迭代与排错日志
└── lightrag/                     # 底层 LightRAG 图谱与向量检索内核
```

---

## 快速启动

### 1. 环境准备

依赖 Python 3.10+ 与 [`uv`](https://docs.astral.sh/uv/)，在项目根目录配置 `.env`（参考 `env.example`，填好阿里云百炼或 OpenAI 兼容接口密钥，并设置 `NO_PROXY=*` 避免本地回环走系统代理）：

```powershell
uv sync --extra api
```

### 2. 启动底层 LightRAG 引擎（9621 端口）

```powershell
uv run lightrag-server
```

浏览器访问 `http://127.0.0.1:9621/webui/` 上传 `data/nebula_kb/` 下的 5 篇运维文档完成建库。

### 3. 启动 NebulaOps FastAPI 网关（8000 端口）

```powershell
uv run python -m ops_gateway.app
```

打开 Swagger 交互文档：`http://127.0.0.1:8000/docs`。

### 4. 运行验收测试与 20 题基准评测

```powershell
# 四链路端到端验证（越界拒答 / 快车道 / 慢车道 / 缓存命中）
uv run python scripts/test_gateway.py

# 全量 20 题消融对比评测（生成 docs/eval_report.md）
uv run python scripts/eval_benchmark.py
```

---

## 致谢

底层知识图谱构建与混合检索内核基于开源项目 [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG)，本项目在其基础上完成了业务网关封装、路由与缓存架构扩展及自动化评测体系建设。
