"""
Semantic cache benchmark — how many LLM calls and how much P95 latency does it save?

Runs the real FastAPI app in-process (TestClient, so guardrails + LangGraph + Qdrant + FlashRank
all execute) over a fixed workload, twice:
  run A: semantic cache OFF
  run B: semantic cache ON (starts empty)

LLM calls are COUNTED, not estimated: every outgoing HTTP request to api.groq.com or
api.portkey.ai (guardrails, planner, responder) is intercepted at the httpx transport layer.

Workload (evals/cache_workload.json): each golden question once, then a reworded paraphrase
of each, every query in a fresh thread. The savings are a property of this workload's repeat
rate — a workload with no repeated intents would show ~0% savings, so always quote the
workload alongside the numbers.

Usage:
  python -m evals.cache_benchmark            # both runs
Writes evals/results/cache_benchmark.json
"""
import json
import os
import statistics
import time
import uuid
from collections import Counter
from datetime import datetime, timezone

import httpx

WORKLOAD_PATH = os.path.join("evals", "cache_workload.json")
RESULTS_PATH = os.path.join("evals", "results", "cache_benchmark.json")
DELAY_S = float(os.getenv("CACHE_BENCH_DELAY_S", "8"))  # stay under Groq free-tier TPM

LLM_HOSTS = ("api.groq.com", "api.portkey.ai")
_calls: Counter = Counter()


def _install_counter():
    """Count every LLM HTTP request, sync or async, regardless of which SDK makes it."""
    orig_send, orig_asend = httpx.Client.send, httpx.AsyncClient.send

    def send(self, request, *a, **kw):
        if request.url.host in LLM_HOSTS:
            _calls[request.url.host] += 1
        return orig_send(self, request, *a, **kw)

    async def asend(self, request, *a, **kw):
        if request.url.host in LLM_HOSTS:
            _calls[request.url.host] += 1
        return await orig_asend(self, request, *a, **kw)

    httpx.Client.send, httpx.AsyncClient.send = send, asend


def p95(values: list[float]) -> float:
    return statistics.quantiles(values, n=20, method="inclusive")[18]


def run(client, workload: list[dict], cache_on: bool) -> dict:
    import app.main as main
    main.SEMANTIC_CACHE_ENABLED = cache_on
    main.semantic_cache.clear()

    rows = []
    for i, item in enumerate(workload, 1):
        before = sum(_calls.values())
        t0 = time.perf_counter()
        resp = client.post("/query", json={"q": item["q"], "thread_id": f"bench-{uuid.uuid4()}"})
        latency_ms = (time.perf_counter() - t0) * 1000
        body = resp.json()
        llm_calls = sum(_calls.values()) - before
        tp = body.get("thought_process") or []
        hit = any("Semantic Hit" in s for s in tp)
        cache = body.get("cache") or {}
        rows.append({"i": i, "id": item["id"], "kind": item["kind"], "q": item["q"],
                     "latency_ms": round(latency_ms, 1), "llm_calls": llm_calls,
                     "semantic_hit": hit, "similarity": cache.get("similarity"),
                     "matched_question": cache.get("matched_question"), "status": body.get("status")})
        print(f"[{'ON ' if cache_on else 'OFF'}] {i:>2}/{len(workload)} {latency_ms:7.0f}ms "
              f"calls={llm_calls} {'HIT ' if hit else '    '}{body.get('status', '')[:40]} | {item['q'][:50]}")
        if not hit:
            time.sleep(DELAY_S)

    ok = [r for r in rows if r["status"] != "error"]
    lat = [r["latency_ms"] for r in ok]
    return {
        "cache_on": cache_on,
        "queries": len(rows),
        "errors": len(rows) - len(ok),
        "llm_calls_total": sum(r["llm_calls"] for r in rows),
        "semantic_hits": sum(r["semantic_hit"] for r in rows),
        "latency_ms": {"p50": round(statistics.median(lat), 1), "p95": round(p95(lat), 1),
                       "mean": round(statistics.mean(lat), 1)},
        "per_query": rows,
    }


def main():
    import logfire
    logfire.configure(service_name="cache-benchmark", send_to_logfire="if-token-present", console=False)
    _install_counter()

    from fastapi.testclient import TestClient
    from app.main import app, semantic_cache

    with open(WORKLOAD_PATH, encoding="utf-8") as f:
        workload = json.load(f)["queries"]

    with TestClient(app) as client:  # runs startup → guardrails initialised
        off = run(client, workload, cache_on=False)
        on = run(client, workload, cache_on=True)

    # Was each hit served the answer for the right question?
    golden_q = {w["id"]: w["q"] for w in workload if w["kind"] == "original"}
    hits = [r for r in on["per_query"] if r["semantic_hit"]]
    correct = sum(r["matched_question"] == golden_q.get(r["id"]) for r in hits)

    summary = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "workload": {"file": WORKLOAD_PATH, "queries": len(workload),
                     "originals": sum(w["kind"] == "original" for w in workload),
                     "paraphrases": sum(w["kind"] == "paraphrase" for w in workload)},
        "threshold": semantic_cache.threshold,
        "cache_off": {k: v for k, v in off.items() if k != "per_query"},
        "cache_on": {k: v for k, v in on.items() if k != "per_query"},
        "llm_call_reduction_pct": round((1 - on["llm_calls_total"] / off["llm_calls_total"]) * 100, 2)
        if off["llm_calls_total"] else None,
        "p95_latency_reduction_pct": round((1 - on["latency_ms"]["p95"] / off["latency_ms"]["p95"]) * 100, 2),
        "hits_by_kind": dict(Counter(r["kind"] for r in hits)),
        "hits_matched_correct_question": correct,
        "hits_matched_wrong_question": len(hits) - correct,
        "golden_questions": golden_q,
        "per_query_off": off["per_query"],
        "per_query_on": on["per_query"],
    }
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nLLM calls: off={off['llm_calls_total']}  on={on['llm_calls_total']}  "
          f"→ {summary['llm_call_reduction_pct']}% fewer")
    print(f"P95 latency: off={off['latency_ms']['p95']}ms  on={on['latency_ms']['p95']}ms  "
          f"→ {summary['p95_latency_reduction_pct']}% lower")
    print(f"Semantic hits: {on['semantic_hits']} ({summary['hits_by_kind']}), "
          f"{correct} matched the right question, {len(hits) - correct} wrong. Saved → {RESULTS_PATH}")


if __name__ == "__main__":
    main()
