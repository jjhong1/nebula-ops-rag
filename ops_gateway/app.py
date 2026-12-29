"""NebulaOps FastAPI Gateway: Agentic Routing + Dual Cache + Graceful Fallback."""

from __future__ import annotations

import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .cache import QueryCache, build_cache_key
from .config import settings
from .rag_client import ResilientLightRAGClient
from .router_agent import IntentRouterAgent

OUT_OF_SCOPE_REPLY = (
    "抱歉，我是星云电商（NebulaMall）运维知识库助手，仅支持解答微服务架构、中间件规范、"
    "生产故障复盘、发布回滚 SOP 及告警 SLA 相关问题。该问题超出当前知识库范围。"
)

app = FastAPI(
    title="NebulaOps Agentic GraphRAG Gateway",
    version="1.0.0",
    description="基于 LightRAG 的企业运维智能问答网关：意图路由分流 + 高频缓存 + 异常降级",
)

router_agent = IntentRouterAgent(settings)
rag_client = ResilientLightRAGClient(settings)
query_cache = QueryCache(
    redis_url=settings.redis_url,
    ttl_sec=settings.cache_ttl_sec,
    max_entries=settings.cache_max_entries,
)

# Lightweight in-memory observability counters
metrics_state: dict[str, Any] = {
    "total_requests": 0,
    "cache_hits": 0,
    "cache_misses": 0,
    "degraded_requests": 0,
    "routes": {"simple_fact": 0, "complex_ops": 0, "out_of_scope": 0},
    "total_latency_ms": 0.0,
}


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, description="用户提问内容")
    use_cache: bool = Field(default=True, description="是否启用高频查询缓存")
    force_mode: Literal["naive", "mix", "hybrid"] | None = Field(
        default=None,
        description="可选：强制指定底层检索模式（用于消融评测对比）",
    )


class TraceInfo(BaseModel):
    intent: str
    planned_mode: str
    executed_mode: str
    enable_rerank: bool
    router_source: str
    route_reason: str
    cache_hit: bool
    cache_backend: str
    degraded: bool
    degrade_reason: str | None = None
    router_latency_ms: float
    rag_latency_ms: float
    total_latency_ms: float


class AskResponse(BaseModel):
    answer: str
    references: list[dict[str, Any]]
    trace: TraceInfo


@app.get("/health")
async def health() -> dict[str, Any]:
    upstream = await rag_client.check_health()
    return {
        "gateway": "ok",
        "cache_backend": query_cache.backend,
        "cache_entries": query_cache.size(),
        "upstream_lightrag": upstream,
    }


@app.get("/api/v1/metrics")
async def get_metrics() -> dict[str, Any]:
    total = metrics_state["total_requests"]
    hits = metrics_state["cache_hits"]
    return {
        "total_requests": total,
        "cache_backend": query_cache.backend,
        "cache_entries": query_cache.size(),
        "cache_hits": hits,
        "cache_misses": metrics_state["cache_misses"],
        "cache_hit_rate": round(hits / total, 4) if total else 0.0,
        "degraded_requests": metrics_state["degraded_requests"],
        "route_distribution": metrics_state["routes"],
        "avg_latency_ms": round(metrics_state["total_latency_ms"] / total, 1) if total else 0.0,
    }


@app.delete("/api/v1/cache")
async def clear_cache() -> dict[str, Any]:
    removed = query_cache.clear()
    return {"cleared_entries": removed, "cache_backend": query_cache.backend}


@app.post("/api/v1/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    req_start = time.perf_counter()
    metrics_state["total_requests"] += 1

    cache_key = build_cache_key(req.query, req.force_mode)
    if req.use_cache:
        cached = query_cache.get(cache_key)
        if cached is not None:
            metrics_state["cache_hits"] += 1
            total_ms = round((time.perf_counter() - req_start) * 1000, 1)
            metrics_state["total_latency_ms"] += total_ms
            trace_data = dict(cached["trace"])
            trace_data.update(
                {
                    "cache_hit": True,
                    "cache_backend": query_cache.backend,
                    "router_latency_ms": 0.0,
                    "rag_latency_ms": 0.0,
                    "total_latency_ms": total_ms,
                }
            )
            return AskResponse(
                answer=cached["answer"],
                references=cached["references"],
                trace=TraceInfo(**trace_data),
            )

    metrics_state["cache_misses"] += 1

    # Step 1: Agentic Intent Routing
    decision = await router_agent.route(req.query, force_mode=req.force_mode)
    metrics_state["routes"][decision.intent] = metrics_state["routes"].get(decision.intent, 0) + 1

    # Step 2: Out-of-scope guardrail (zero RAG cost)
    if decision.intent == "out_of_scope":
        total_ms = round((time.perf_counter() - req_start) * 1000, 1)
        metrics_state["total_latency_ms"] += total_ms
        resp_obj = AskResponse(
            answer=OUT_OF_SCOPE_REPLY,
            references=[],
            trace=TraceInfo(
                intent=decision.intent,
                planned_mode="none",
                executed_mode="none",
                enable_rerank=False,
                router_source=decision.router_source,
                route_reason=decision.reason,
                cache_hit=False,
                cache_backend=query_cache.backend,
                degraded=False,
                degrade_reason=None,
                router_latency_ms=decision.router_latency_ms,
                rag_latency_ms=0.0,
                total_latency_ms=total_ms,
            ),
        )
        if req.use_cache:
            query_cache.set(cache_key, resp_obj.model_dump())
        return resp_obj

    # Step 3: Resilient upstream LightRAG query with slow->fast fallback
    try:
        rag_res = await rag_client.query_with_fallback(
            query=req.query,
            mode=decision.rag_mode,
            enable_rerank=decision.enable_rerank,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    if rag_res.degraded:
        metrics_state["degraded_requests"] += 1

    total_ms = round((time.perf_counter() - req_start) * 1000, 1)
    metrics_state["total_latency_ms"] += total_ms

    resp_obj = AskResponse(
        answer=rag_res.answer,
        references=rag_res.references,
        trace=TraceInfo(
            intent=decision.intent,
            planned_mode=decision.rag_mode,
            executed_mode=rag_res.executed_mode,
            enable_rerank=decision.enable_rerank and not rag_res.degraded,
            router_source=decision.router_source,
            route_reason=decision.reason,
            cache_hit=False,
            cache_backend=query_cache.backend,
            degraded=rag_res.degraded,
            degrade_reason=rag_res.degrade_reason,
            router_latency_ms=decision.router_latency_ms,
            rag_latency_ms=rag_res.rag_latency_ms,
            total_latency_ms=total_ms,
        ),
    )

    if req.use_cache and not rag_res.degraded:
        query_cache.set(cache_key, resp_obj.model_dump())

    return resp_obj


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "ops_gateway.app:app",
        host=settings.gateway_host,
        port=settings.gateway_port,
        reload=False,
    )
