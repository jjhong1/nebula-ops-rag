"""Dual-backend query cache: Redis with automatic in-memory LRU+TTL fallback."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import OrderedDict
from threading import Lock
from typing import Any


def normalize_query(query: str) -> str:
    """Normalize punctuation/whitespace so minor formatting diffs still hit cache."""
    text = query.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def build_cache_key(query: str, force_mode: str | None = None) -> str:
    norm = normalize_query(query)
    mode_tag = force_mode or "auto"
    digest = hashlib.sha256(f"{mode_tag}::{norm}".encode("utf-8")).hexdigest()[:24]
    return f"nebula_ops:q:{digest}"


class QueryCache:
    """Attempts Redis if configured; transparently falls back to local TTL LRU cache."""

    def __init__(self, redis_url: str = "", ttl_sec: int = 600, max_entries: int = 512) -> None:
        self.ttl_sec = ttl_sec
        self.max_entries = max_entries
        self._lock = Lock()
        self._local: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._redis = None
        self.backend = "memory"

        if redis_url:
            try:
                import redis  # type: ignore

                client = redis.Redis.from_url(
                    redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1.5,
                    socket_timeout=1.5,
                )
                client.ping()
                self._redis = client
                self.backend = "redis"
            except Exception:
                self._redis = None
                self.backend = "memory"

    def get(self, key: str) -> dict[str, Any] | None:
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
                if raw:
                    return json.loads(raw)
                return None
            except Exception:
                pass

        now = time.monotonic()
        with self._lock:
            entry = self._local.get(key)
            if entry is None:
                return None
            expire_at, payload = entry
            if now >= expire_at:
                self._local.pop(key, None)
                return None
            self._local.move_to_end(key)
            return payload

    def set(self, key: str, payload: dict[str, Any]) -> None:
        if self._redis is not None:
            try:
                self._redis.setex(key, self.ttl_sec, json.dumps(payload, ensure_ascii=False))
                return
            except Exception:
                pass

        expire_at = time.monotonic() + self.ttl_sec
        with self._lock:
            self._local[key] = (expire_at, payload)
            self._local.move_to_end(key)
            while len(self._local) > self.max_entries:
                self._local.popitem(last=False)

    def clear(self) -> int:
        cleared = 0
        if self._redis is not None:
            try:
                keys = list(self._redis.scan_iter(match="nebula_ops:q:*"))
                if keys:
                    cleared += int(self._redis.delete(*keys))
            except Exception:
                pass

        with self._lock:
            cleared += len(self._local)
            self._local.clear()
        return cleared

    def size(self) -> int:
        if self._redis is not None:
            try:
                return sum(1 for _ in self._redis.scan_iter(match="nebula_ops:q:*"))
            except Exception:
                pass
        with self._lock:
            return len(self._local)
