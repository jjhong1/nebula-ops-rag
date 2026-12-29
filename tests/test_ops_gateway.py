"""Unit tests for NebulaOps FastAPI Gateway (ops_gateway).

Covers all core engineering invariants with zero external network/API dependencies:
  1. Dual-backend QueryCache: key normalization, LRU eviction, TTL expiration, Redis -> memory fallback
  2. Agentic IntentRouterAgent: forced mode, LLM JSON parsing (including fenced JSON), timeout/malformed -> rule fallback
  3. ResilientLightRAGClient: happy path, transient retry recovery, slow(mix) -> fast(naive) auto-degradation, total failure
  4. FastAPI Gateway endpoints: out-of-scope zero-RAG guardrail, cache hit 0ms bypass, degraded answers NOT polluting cache, metrics & health

Run with:
    uv run --with pytest python -m pytest tests/test_ops_gateway.py -v
"""

from __future__ import annotations

import asyncio
import sys
import types
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

import ops_gateway.app as gateway_app
import ops_gateway.cache as cache_mod
import ops_gateway.rag_client as rag_client_mod
import ops_gateway.router_agent as router_mod
from ops_gateway.cache import QueryCache, build_cache_key, normalize_query
from ops_gateway.config import GatewaySettings
from ops_gateway.rag_client import RagResult, ResilientLightRAGClient
from ops_gateway.router_agent import IntentRouterAgent, RouteDecision, _extract_json_obj

# Satisfy LightRAG tests/conftest.py CI marker gate (all tests here are pure offline mocks)
pytestmark = pytest.mark.offline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_settings(**overrides: Any) -> GatewaySettings:
    defaults: dict[str, Any] = {
        "lightrag_base_url": "http://127.0.0.1:9621",
        "lightrag_api_key": "",
        "llm_base_url": "https://mock-llm.local/v1",
        "llm_api_key": "test-dummy-key",
        "router_model": "qwen3.8-flash",
        "router_timeout_sec": 3.0,
        "fast_lane_timeout_sec": 5.0,
        "slow_lane_timeout_sec": 10.0,
        "fallback_timeout_sec": 5.0,
        "max_retries": 1,
        "redis_url": "",
        "cache_ttl_sec": 60,
        "cache_max_entries": 16,
    }
    defaults.update(overrides)
    return GatewaySettings(**defaults)


class _DummyResponse:
    def __init__(self, status_code: int = 200, json_data: dict[str, Any] | None = None) -> None:
        self.status_code = status_code
        self._json_data = json_data or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            req = httpx.Request("POST", "http://mock.local")
            resp = httpx.Response(self.status_code, request=req)
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=req,
                response=resp,
            )

    def json(self) -> dict[str, Any]:
        return self._json_data


class _MockAsyncClientFactory:
    """Replaces httpx.AsyncClient and records calls while serving scripted outcomes."""

    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> "_MockAsyncClientFactory":
        self.last_init_kwargs = kwargs
        return self

    async def __aenter__(self) -> "_MockAsyncClientFactory":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    async def post(self, url: str, headers: dict[str, str] | None = None, json: dict[str, Any] | None = None) -> Any:
        self.calls.append({"method": "POST", "url": url, "headers": headers, "json": json})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def get(self, url: str, headers: dict[str, str] | None = None) -> Any:
        self.calls.append({"method": "GET", "url": url, "headers": headers})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


# ---------------------------------------------------------------------------
# 1. Dual-Backend QueryCache Tests
# ---------------------------------------------------------------------------


def test_cache_key_normalization_and_mode_isolation() -> None:
    assert normalize_query("  PayGateway   SLA  ") == "paygateway sla"
    k1 = build_cache_key("PayGateway 负责人是谁？")
    k2 = build_cache_key("  paygateway   负责人是谁？  ")
    k_naive = build_cache_key("PayGateway 负责人是谁？", force_mode="naive")
    k_mix = build_cache_key("PayGateway 负责人是谁？", force_mode="mix")

    assert k1 == k2
    assert k1 != k_naive
    assert k_naive != k_mix


def test_cache_lru_eviction_order() -> None:
    cache = QueryCache(redis_url="", ttl_sec=300, max_entries=2)
    assert cache.backend == "memory"

    cache.set("k1", {"v": 1})
    cache.set("k2", {"v": 2})
    # Touch k1 so k2 becomes least recently used
    assert cache.get("k1") == {"v": 1}

    cache.set("k3", {"v": 3})
    assert cache.size() == 2
    assert cache.get("k2") is None
    assert cache.get("k1") == {"v": 1}
    assert cache.get("k3") == {"v": 3}


def test_cache_ttl_expiration(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr(cache_mod.time, "monotonic", lambda: now[0])

    cache = QueryCache(redis_url="", ttl_sec=10, max_entries=8)
    cache.set("hot_key", {"answer": "王强"})

    now[0] = 109.5
    assert cache.get("hot_key") == {"answer": "王强"}

    # Reach TTL boundary -> expired and evicted
    now[0] = 110.0
    assert cache.get("hot_key") is None
    assert cache.size() == 0


def test_cache_redis_failure_degrades_to_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_redis_mod = types.ModuleType("redis")

    class _BrokenRedisClient:
        @staticmethod
        def from_url(*args: Any, **kwargs: Any) -> "_BrokenRedisClient":
            return _BrokenRedisClient()

        def ping(self) -> None:
            raise ConnectionError("Redis server unreachable")

    fake_redis_mod.Redis = _BrokenRedisClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "redis", fake_redis_mod)

    cache = QueryCache(redis_url="redis://127.0.0.1:6379/0", ttl_sec=60, max_entries=8)
    assert cache.backend == "memory"

    cache.set("k", {"ok": True})
    assert cache.get("k") == {"ok": True}
    assert cache.clear() == 1
    assert cache.size() == 0


# ---------------------------------------------------------------------------
# 2. Agentic IntentRouterAgent Tests
# ---------------------------------------------------------------------------


def test_extract_json_obj_handles_markdown_fences() -> None:
    fenced = '```json\n{"intent": "complex_ops", "reason": "涉及跨服务排障"}\n```'
    assert _extract_json_obj(fenced) == {"intent": "complex_ops", "reason": "涉及跨服务排障"}
    wrapped = '分类结果如下：{"intent": "simple_fact", "reason": "单点参数查询"} 谢谢'
    assert _extract_json_obj(wrapped) == {"intent": "simple_fact", "reason": "单点参数查询"}
    assert _extract_json_obj("not json at all") is None


def test_router_forced_mode_bypasses_llm() -> None:
    router = IntentRouterAgent(_make_settings())

    d_naive = asyncio.run(router.route("任意问题", force_mode="naive"))
    assert d_naive.router_source == "forced"
    assert d_naive.rag_mode == "naive"
    assert d_naive.enable_rerank is False

    d_mix = asyncio.run(router.route("任意问题", force_mode="mix"))
    assert d_mix.router_source == "forced"
    assert d_mix.rag_mode == "mix"
    assert d_mix.enable_rerank is True


@pytest.mark.parametrize(
    ("llm_intent", "expected_mode", "expected_rerank"),
    [
        ("simple_fact", "naive", False),
        ("complex_ops", "mix", True),
        ("out_of_scope", "none", False),
    ],
)
def test_router_llm_valid_classification(
    monkeypatch: pytest.MonkeyPatch,
    llm_intent: str,
    expected_mode: str,
    expected_rerank: bool,
) -> None:
    mock_resp = _DummyResponse(
        200,
        {
            "choices": [
                {
                    "message": {
                        "content": f'{{"intent": "{llm_intent}", "reason": "LLM测试分类"}}'
                    }
                }
            ]
        },
    )
    factory = _MockAsyncClientFactory([mock_resp])
    monkeypatch.setattr(router_mod.httpx, "AsyncClient", factory)

    router = IntentRouterAgent(_make_settings())
    decision = asyncio.run(router.route("测试运维查询"))

    assert decision.router_source == "llm"
    assert decision.intent == llm_intent
    assert decision.rag_mode == expected_mode
    assert decision.enable_rerank is expected_rerank
    assert factory.last_init_kwargs.get("trust_env") is False


def test_router_timeout_degrades_to_rule_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = _MockAsyncClientFactory(
        [
            httpx.ReadTimeout("LLM router timeout"),
            httpx.ConnectError("LLM unreachable"),
            _DummyResponse(200, {"choices": [{"message": {"content": "invalid-json"}}]}),
        ]
    )
    monkeypatch.setattr(router_mod.httpx, "AsyncClient", factory)

    router = IntentRouterAgent(_make_settings())

    # 1. Timeout on out-of-scope query -> rule fallback rejects cleanly
    d_oos = asyncio.run(router.route("今天杭州西湖天气怎么样？"))
    assert d_oos.router_source == "rule_fallback"
    assert d_oos.intent == "out_of_scope"
    assert d_oos.rag_mode == "none"

    # 2. ConnectError on complex ops query -> rule fallback selects mix + rerank
    d_complex = asyncio.run(router.route("PayGateway 回调风暴导致订单库死锁怎么排查和止损？"))
    assert d_complex.router_source == "rule_fallback"
    assert d_complex.intent == "complex_ops"
    assert d_complex.rag_mode == "mix"
    assert d_complex.enable_rerank is True

    # 3. Invalid JSON on simple fact query -> rule fallback selects naive fast lane
    d_simple = asyncio.run(router.route("PayGateway 的负责人是谁？"))
    assert d_simple.router_source == "rule_fallback"
    assert d_simple.intent == "simple_fact"
    assert d_simple.rag_mode == "naive"
    assert d_simple.enable_rerank is False


# ---------------------------------------------------------------------------
# 3. ResilientLightRAGClient Tests (Retry & Slow->Fast Degradation)
# ---------------------------------------------------------------------------


def test_rag_client_retry_recovers_without_degradation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rag_client_mod.asyncio, "sleep", AsyncMock())
    factory = _MockAsyncClientFactory(
        [
            httpx.ReadTimeout("transient timeout"),
            _DummyResponse(200, {"response": "重试成功答案", "references": [{"file": "01.md"}]}),
        ]
    )
    monkeypatch.setattr(rag_client_mod.httpx, "AsyncClient", factory)

    client = ResilientLightRAGClient(_make_settings(max_retries=1))
    res = asyncio.run(client.query_with_fallback("库存超卖原因", mode="mix", enable_rerank=True))

    assert res.degraded is False
    assert res.executed_mode == "mix"
    assert res.answer == "重试成功答案"
    assert len(factory.calls) == 2
    assert factory.calls[0]["json"]["mode"] == "mix"
    assert factory.calls[1]["json"]["mode"] == "mix"


def test_rag_client_mix_failure_degrades_automatically_to_naive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rag_client_mod.asyncio, "sleep", AsyncMock())
    factory = _MockAsyncClientFactory(
        [
            httpx.ReadTimeout("mix attempt 1 timeout"),
            httpx.ReadTimeout("mix attempt 2 timeout"),
            _DummyResponse(200, {"response": "降级后的向量兜底答案", "references": [{"file": "03.md"}]}),
        ]
    )
    monkeypatch.setattr(rag_client_mod.httpx, "AsyncClient", factory)

    client = ResilientLightRAGClient(_make_settings(max_retries=1))
    res = asyncio.run(client.query_with_fallback("复杂故障排障", mode="mix", enable_rerank=True))

    assert res.degraded is True
    assert res.executed_mode == "naive"
    assert res.answer == "降级后的向量兜底答案"
    assert res.degrade_reason is not None and "ReadTimeout" in res.degrade_reason
    # 2 mix attempts + 1 naive fallback
    assert len(factory.calls) == 3
    assert factory.calls[2]["json"]["mode"] == "naive"
    assert factory.calls[2]["json"]["enable_rerank"] is False


def test_rag_client_raises_when_primary_and_fallback_both_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rag_client_mod.asyncio, "sleep", AsyncMock())
    factory = _MockAsyncClientFactory(
        [
            _DummyResponse(500),
            _DummyResponse(500),
            _DummyResponse(500),
        ]
    )
    monkeypatch.setattr(rag_client_mod.httpx, "AsyncClient", factory)

    client = ResilientLightRAGClient(_make_settings(max_retries=1))
    with pytest.raises(RuntimeError, match=r"Fallback\(naive\) failed"):
        asyncio.run(client.query_with_fallback("故障排障", mode="mix", enable_rerank=True))


def test_rag_client_check_health(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = _MockAsyncClientFactory(
        [
            _DummyResponse(200),
            httpx.ConnectError("connection refused"),
        ]
    )
    monkeypatch.setattr(rag_client_mod.httpx, "AsyncClient", factory)

    client = ResilientLightRAGClient(_make_settings())
    assert asyncio.run(client.check_health()) == {"reachable": True, "status_code": 200}
    down = asyncio.run(client.check_health())
    assert down["reachable"] is False
    assert "connection refused" in down["error"]


# ---------------------------------------------------------------------------
# 4. FastAPI Gateway End-to-End Integration Tests (Mocked Downstream)
# ---------------------------------------------------------------------------


@pytest.fixture()
def api_client() -> TestClient:
    gateway_app.query_cache.clear()
    gateway_app.metrics_state["total_requests"] = 0
    gateway_app.metrics_state["cache_hits"] = 0
    gateway_app.metrics_state["cache_misses"] = 0
    gateway_app.metrics_state["degraded_requests"] = 0
    gateway_app.metrics_state["routes"] = {"simple_fact": 0, "complex_ops": 0, "out_of_scope": 0}
    gateway_app.metrics_state["total_latency_ms"] = 0.0
    return TestClient(gateway_app.app)


def test_api_out_of_scope_short_circuits_rag(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_route = AsyncMock(
        return_value=RouteDecision(
            intent="out_of_scope",
            rag_mode="none",
            enable_rerank=False,
            reason="无关闲聊",
            router_source="llm",
            router_latency_ms=42.0,
        )
    )
    mock_rag = AsyncMock()
    monkeypatch.setattr(gateway_app.router_agent, "route", mock_route)
    monkeypatch.setattr(gateway_app.rag_client, "query_with_fallback", mock_rag)

    resp = api_client.post("/api/v1/ask", json={"query": "红烧肉怎么做？", "use_cache": True})
    assert resp.status_code == 200
    body = resp.json()

    assert body["answer"] == gateway_app.OUT_OF_SCOPE_REPLY
    assert body["trace"]["executed_mode"] == "none"
    assert body["trace"]["rag_latency_ms"] == 0.0
    mock_rag.assert_not_awaited()


def test_api_cache_hit_skips_router_and_rag(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_route = AsyncMock(
        return_value=RouteDecision(
            intent="simple_fact",
            rag_mode="naive",
            enable_rerank=False,
            reason="单点负责人查询",
            router_source="llm",
            router_latency_ms=55.0,
        )
    )
    mock_rag = AsyncMock(
        return_value=RagResult(
            answer="PayGateway 主负责人是王强。",
            references=[{"file": "01_microservice_architecture.md"}],
            executed_mode="naive",
            degraded=False,
            degrade_reason=None,
            rag_latency_ms=320.0,
        )
    )
    monkeypatch.setattr(gateway_app.router_agent, "route", mock_route)
    monkeypatch.setattr(gateway_app.rag_client, "query_with_fallback", mock_rag)

    # First call: cold miss
    r1 = api_client.post("/api/v1/ask", json={"query": "PayGateway 负责人是谁？", "use_cache": True})
    assert r1.status_code == 200
    assert r1.json()["trace"]["cache_hit"] is False
    assert mock_route.await_count == 1
    assert mock_rag.await_count == 1

    # Second call (with extra spaces/casing): cache hit, zero downstream calls
    r2 = api_client.post("/api/v1/ask", json={"query": "  paygateway   负责人是谁？ ", "use_cache": True})
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["answer"] == "PayGateway 主负责人是王强。"
    assert b2["trace"]["cache_hit"] is True
    assert b2["trace"]["router_latency_ms"] == 0.0
    assert b2["trace"]["rag_latency_ms"] == 0.0
    assert mock_route.await_count == 1
    assert mock_rag.await_count == 1

    # Verify /api/v1/metrics and DELETE /api/v1/cache
    metrics = api_client.get("/api/v1/metrics").json()
    assert metrics["total_requests"] == 2
    assert metrics["cache_hits"] == 1
    assert metrics["cache_hit_rate"] == 0.5

    cleared = api_client.delete("/api/v1/cache").json()
    assert cleared["cleared_entries"] == 1


def test_api_degraded_response_is_not_cached(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_route = AsyncMock(
        return_value=RouteDecision(
            intent="complex_ops",
            rag_mode="mix",
            enable_rerank=True,
            reason="跨文档排障",
            router_source="llm",
            router_latency_ms=60.0,
        )
    )
    mock_rag = AsyncMock(
        return_value=RagResult(
            answer="降级兜底回答",
            references=[],
            executed_mode="naive",
            degraded=True,
            degrade_reason="主链路(mix)异常已自动降级为 naive: ReadTimeout",
            rag_latency_ms=800.0,
        )
    )
    monkeypatch.setattr(gateway_app.router_agent, "route", mock_route)
    monkeypatch.setattr(gateway_app.rag_client, "query_with_fallback", mock_rag)

    r1 = api_client.post("/api/v1/ask", json={"query": "热点 Key 引发全站超时怎么止损？", "use_cache": True})
    assert r1.status_code == 200
    t1 = r1.json()["trace"]
    assert t1["planned_mode"] == "mix"
    assert t1["executed_mode"] == "naive"
    assert t1["enable_rerank"] is False
    assert t1["degraded"] is True

    # Degraded result MUST NOT be stored in cache so next request retries primary lane
    assert gateway_app.query_cache.size() == 0
    metrics = api_client.get("/api/v1/metrics").json()
    assert metrics["degraded_requests"] == 1


def test_api_health_endpoint(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        gateway_app.rag_client,
        "check_health",
        AsyncMock(return_value={"reachable": True, "status_code": 200}),
    )
    resp = api_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["gateway"] == "ok"
    assert data["upstream_lightrag"]["reachable"] is True
