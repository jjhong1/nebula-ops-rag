"""Gateway configuration loaded from project .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Automatically load .env from repository root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _get_env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _get_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class GatewaySettings:
    # Gateway server
    gateway_host: str = os.getenv("GATEWAY_HOST", "127.0.0.1")
    gateway_port: int = _get_env_int("GATEWAY_PORT", 8000)

    # Upstream LightRAG server
    lightrag_base_url: str = os.getenv(
        "LIGHTRAG_BASE_URL",
        f"http://127.0.0.1:{os.getenv('PORT', '9621')}",
    ).rstrip("/")
    lightrag_api_key: str = os.getenv("LIGHTRAG_API_KEY", "")

    # LLM for Agentic Intent Router (reuses .env Bailian config)
    llm_base_url: str = os.getenv("LLM_BINDING_HOST", "").rstrip("/")
    llm_api_key: str = os.getenv("LLM_BINDING_API_KEY", "")
    router_model: str = os.getenv("ROUTER_LLM_MODEL", os.getenv("LLM_MODEL", "qwen3.8-flash"))
    router_timeout_sec: float = _get_env_float("ROUTER_TIMEOUT_SEC", 8.0)

    # Retrieval timeouts & resilience
    fast_lane_timeout_sec: float = _get_env_float("FAST_LANE_TIMEOUT_SEC", 25.0)
    slow_lane_timeout_sec: float = _get_env_float("SLOW_LANE_TIMEOUT_SEC", 45.0)
    fallback_timeout_sec: float = _get_env_float("FALLBACK_TIMEOUT_SEC", 25.0)
    max_retries: int = _get_env_int("GATEWAY_MAX_RETRIES", 1)

    # Cache (Redis optional; auto-degrades to local LRU+TTL cache)
    redis_url: str = os.getenv("GATEWAY_REDIS_URL", "")
    cache_ttl_sec: int = _get_env_int("GATEWAY_CACHE_TTL_SEC", 600)
    cache_max_entries: int = _get_env_int("GATEWAY_CACHE_MAX_ENTRIES", 512)


settings = GatewaySettings()
