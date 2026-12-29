"""Resilient async LightRAG client with retries and automatic slow-to-fast fallback."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import GatewaySettings


@dataclass
class RagResult:
    answer: str
    references: list[dict[str, Any]]
    executed_mode: str
    degraded: bool
    degrade_reason: str | None
    rag_latency_ms: float


class ResilientLightRAGClient:
    def __init__(self, settings: GatewaySettings) -> None:
        self.settings = settings

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.settings.lightrag_api_key:
            headers["X-API-Key"] = self.settings.lightrag_api_key
        return headers

    async def _post_query(
        self,
        query: str,
        mode: str,
        enable_rerank: bool,
        timeout_sec: float,
    ) -> tuple[str, list[dict[str, Any]]]:
        url = f"{self.settings.lightrag_base_url}/query"
        payload: dict[str, Any] = {
            "query": query,
            "mode": mode,
            "enable_rerank": enable_rerank,
            "stream": False,
        }
        # trust_env=False bypasses Windows system proxy for local loopback calls
        async with httpx.AsyncClient(timeout=timeout_sec, trust_env=False) as client:
            resp = await client.post(url, headers=self._headers(), json=payload)
            resp.raise_for_status()
            data = resp.json()
            answer = str(data.get("response", "")).strip()
            refs = data.get("references") or []
            if not isinstance(refs, list):
                refs = []
            return answer, refs

    async def query_with_fallback(
        self,
        query: str,
        mode: str,
        enable_rerank: bool,
    ) -> RagResult:
        start = time.perf_counter()
        timeout_sec = (
            self.settings.fast_lane_timeout_sec
            if mode == "naive"
            else self.settings.slow_lane_timeout_sec
        )

        last_err: Exception | None = None
        for attempt in range(self.settings.max_retries + 1):
            try:
                answer, refs = await self._post_query(
                    query=query,
                    mode=mode,
                    enable_rerank=enable_rerank,
                    timeout_sec=timeout_sec,
                )
                return RagResult(
                    answer=answer,
                    references=refs,
                    executed_mode=mode,
                    degraded=False,
                    degrade_reason=None,
                    rag_latency_ms=round((time.perf_counter() - start) * 1000, 1),
                )
            except Exception as exc:
                last_err = exc
                if attempt < self.settings.max_retries:
                    await asyncio.sleep(0.4)

        # If slow lane (mix/hybrid) failed or timed out, degrade automatically to naive vector lane
        if mode != "naive":
            try:
                answer, refs = await self._post_query(
                    query=query,
                    mode="naive",
                    enable_rerank=False,
                    timeout_sec=self.settings.fallback_timeout_sec,
                )
                return RagResult(
                    answer=answer,
                    references=refs,
                    executed_mode="naive",
                    degraded=True,
                    degrade_reason=f"主链路({mode})异常已自动降级为 naive: {type(last_err).__name__}",
                    rag_latency_ms=round((time.perf_counter() - start) * 1000, 1),
                )
            except Exception as fallback_exc:
                raise RuntimeError(
                    f"Primary({mode}) failed: {last_err}; Fallback(naive) failed: {fallback_exc}"
                ) from fallback_exc

        raise RuntimeError(f"Upstream LightRAG query failed: {last_err}") from last_err

    async def check_health(self) -> dict[str, Any]:
        url = f"{self.settings.lightrag_base_url}/health"
        try:
            async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
                resp = await client.get(url, headers=self._headers())
                resp.raise_for_status()
                return {"reachable": True, "status_code": resp.status_code}
        except Exception as exc:
            return {"reachable": False, "error": str(exc)}
