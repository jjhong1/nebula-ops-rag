"""Agentic Intent Router: classifies Ops queries into fast lane, graph lane, or refusal."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Literal

import httpx

from .config import GatewaySettings

IntentType = Literal["simple_fact", "complex_ops", "out_of_scope"]
RagMode = Literal["naive", "mix", "none"]

ROUTER_SYSTEM_PROMPT = """你是星云电商（NebulaMall）运维知识库的前置意图路由 Agent。
知识库仅覆盖星云电商的：微服务拓扑与负责人、Redis/PostgreSQL/Kafka 中间件规范、2026年生产故障复盘、灰度发布与回滚 SOP、告警 SLA 与值班升级机制。

请将用户输入严格分类为以下三类之一，并只输出合法 JSON（不要输出其他解释文字）：
1. "simple_fact"：单点事实/定义/单一参数/单一负责人查询（例如“某服务的负责人是谁”“Redis 幂等键 TTL 是多久”“封网时间是什么”）。
2. "complex_ops"：涉及跨服务依赖链路、故障根因排查、多条件影响分析、综合止损与 SLA 协同拉人、多个文档对比总结的问题。
3. "out_of_scope"：与星云电商运维/研发/架构/故障完全无关的闲聊或外部常识问题（例如天气、做菜、写诗、股票、娱乐新闻）。

输出 JSON 格式：
{"intent": "simple_fact|complex_ops|out_of_scope", "reason": "不超过25字的分类依据"}
"""

# Deterministic fallback rules if LLM router times out or returns invalid JSON
COMPLEX_KEYWORDS = (
    "链路", "影响", "根因", "排查", "雪崩", "死锁", "超卖", "降级", "止损",
    "回滚", "协同", "拉哪些人", "历史案例", "复盘", "对比", "为什么", "如何联动",
    "故障", "级联", "积压",
)
OPS_DOMAIN_KEYWORDS = (
    "星云", "nebula", "order", "inventory", "pay", "coupon", "risk", "notification",
    "gateway", "redis", "postgres", "pgbouncer", "kafka", "argocd", "sla", "sop",
    "p0", "p1", "p2", "inc-", "订单", "库存", "支付", "优惠券", "风控", "通知",
    "网关", "灰度", "封网", "回滚", "负责人", "告警", "值班", "慢查询", "幂等",
    "分布式锁", "乐观锁", "看门狗", "超卖", "微服务", "分片", "扩容", "复盘",
)


@dataclass
class RouteDecision:
    intent: IntentType
    rag_mode: RagMode
    enable_rerank: bool
    reason: str
    router_source: Literal["llm", "rule_fallback", "forced"]
    router_latency_ms: float


def _intent_to_plan(intent: IntentType) -> tuple[RagMode, bool]:
    if intent == "simple_fact":
        return "naive", False
    if intent == "complex_ops":
        return "mix", True
    return "none", False


def _rule_fallback_classify(query: str) -> tuple[IntentType, str]:
    q = query.lower()
    in_domain = any(kw in q for kw in OPS_DOMAIN_KEYWORDS)
    if not in_domain:
        return "out_of_scope", "规则兜底：未命中运维业务域关键词"
    is_complex = any(kw in q for kw in COMPLEX_KEYWORDS) or len(query) >= 36
    if is_complex:
        return "complex_ops", "规则兜底：命中多跳排障/综合分析特征"
    return "simple_fact", "规则兜底：单点运维事实查询"


def _extract_json_obj(text: str) -> dict | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[^{}]*\}", cleaned, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


class IntentRouterAgent:
    def __init__(self, settings: GatewaySettings) -> None:
        self.settings = settings

    async def route(self, query: str, force_mode: str | None = None) -> RouteDecision:
        start = time.perf_counter()

        if force_mode in ("naive", "mix", "hybrid", "local", "global"):
            rag_mode: RagMode = "naive" if force_mode == "naive" else "mix"
            return RouteDecision(
                intent="simple_fact" if force_mode == "naive" else "complex_ops",
                rag_mode=rag_mode,
                enable_rerank=(force_mode != "naive"),
                reason=f"调用方显式指定检索模式: {force_mode}",
                router_source="forced",
                router_latency_ms=round((time.perf_counter() - start) * 1000, 1),
            )

        if not self.settings.llm_base_url or not self.settings.llm_api_key:
            intent, reason = _rule_fallback_classify(query)
            rag_mode, rerank = _intent_to_plan(intent)
            return RouteDecision(
                intent=intent,
                rag_mode=rag_mode,
                enable_rerank=rerank,
                reason=reason,
                router_source="rule_fallback",
                router_latency_ms=round((time.perf_counter() - start) * 1000, 1),
            )

        url = f"{self.settings.llm_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.router_model,
            "messages": [
                {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
            "temperature": 0.0,
            "max_tokens": 120,
            "enable_thinking": False,
        }

        try:
            # trust_env=False avoids Windows proxy interference for domestic Bailian endpoint
            async with httpx.AsyncClient(
                timeout=self.settings.router_timeout_sec,
                trust_env=False,
            ) as client:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                parsed = _extract_json_obj(content)
                if parsed and parsed.get("intent") in ("simple_fact", "complex_ops", "out_of_scope"):
                    intent: IntentType = parsed["intent"]
                    reason = str(parsed.get("reason", "LLM 意图识别完成"))[:60]
                    rag_mode, rerank = _intent_to_plan(intent)
                    return RouteDecision(
                        intent=intent,
                        rag_mode=rag_mode,
                        enable_rerank=rerank,
                        reason=reason,
                        router_source="llm",
                        router_latency_ms=round((time.perf_counter() - start) * 1000, 1),
                    )
                print(f"[Router Fallback] Unexpected LLM response: {content!r}", flush=True)
        except Exception as exc:
            print(f"[Router Fallback] LLM call failed ({type(exc).__name__}): {exc}", flush=True)

        # Automatic graceful degradation to deterministic rule router
        intent, reason = _rule_fallback_classify(query)
        rag_mode, rerank = _intent_to_plan(intent)
        return RouteDecision(
            intent=intent,
            rag_mode=rag_mode,
            enable_rerank=rerank,
            reason=reason,
            router_source="rule_fallback",
            router_latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )
