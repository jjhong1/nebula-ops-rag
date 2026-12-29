"""End-to-end verification script for NebulaOps FastAPI Gateway."""

from __future__ import annotations

import json
import urllib.request

GATEWAY_URL = "http://127.0.0.1:8000"


def post_ask(query: str, use_cache: bool = True) -> dict:
    payload = {"query": query, "use_cache": use_cache}
    req = urllib.request.Request(
        f"{GATEWAY_URL}/api/v1/ask",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(path: str) -> dict:
    with urllib.request.urlopen(f"{GATEWAY_URL}{path}", timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    print("=== 1. Health Check ===")
    print(json.dumps(get_json("/health"), ensure_ascii=False, indent=2))

    cases = [
        ("越界拒答测试", "今天杭州西湖天气怎么样？推荐一道晚饭菜谱。"),
        ("简单事实（快车道 naive）", "PayGateway 的主负责人是谁？redis-pay-idemp 的 TTL 红线是多久？"),
        ("跨文档排障（慢车道 mix+rerank）", "如果 PayGateway 回调重试风暴引发订单库死锁，涉及哪些历史故障、怎么修复、按 SLA 要拉哪些人？"),
        ("重复高频提问（验证缓存毫秒命中）", "PayGateway 的主负责人是谁？redis-pay-idemp 的 TTL 红线是多久？"),
    ]

    for title, q in cases:
        print(f"\n=== {title} ===")
        print(f"Q: {q}")
        res = post_ask(q, use_cache=True)
        t = res["trace"]
        print(
            f"Route: intent={t['intent']} | mode={t['executed_mode']} | "
            f"rerank={t['enable_rerank']} | cache_hit={t['cache_hit']} | "
            f"source={t['router_source']}"
        )
        print(
            f"Latency: total={t['total_latency_ms']}ms "
            f"(router={t['router_latency_ms']}ms, rag={t['rag_latency_ms']}ms)"
        )
        print(f"Reason: {t['route_reason']}")
        preview = res["answer"].replace("\n", " ")[:180]
        print(f"Answer: {preview}...")

    print("\n=== 5. Gateway Metrics ===")
    print(json.dumps(get_json("/api/v1/metrics"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
