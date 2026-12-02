"""
Retrieval benchmark — does FlashRank reranking improve Recall@5?

Compares, on every rag_sample in evals/golden_dataset.json:
  baseline : Qdrant vector search, top-5
  reranked : Qdrant top-15 → FlashRank cross-encoder → top-5   (the production retriever config)

Metrics (all @5):
  Recall@5  — fraction of a sample's relevant_contexts found in the top-5, averaged over samples
  Hit@5     — fraction of samples with at least one relevant context in the top-5
  MRR@5     — mean reciprocal rank of the first relevant chunk
  Noise@5   — fraction of top-5 chunks that come from the noisy corpus

A relevant context counts as retrieved when >= MATCH_THRESHOLD of its word trigrams appear in
the retrieved chunks. Trigram coverage is robust to the corpus being re-chunked, and generic
noisy text practically never shares 60% of a passage's trigrams by accident.

Usage:
  python -m evals.retrieval_benchmark
Writes evals/results/retrieval_benchmark.json
"""
import json
import os
import re
import statistics
import time
from datetime import datetime, timezone

import logfire
from qdrant_client.http import models

logfire.configure(service_name="retrieval-benchmark", send_to_logfire="if-token-present", console=False)

from app.config import settings  # noqa: E402
from app.services.retrieval.embedding import embed_query  # noqa: E402
from app.services.retrieval.qdrant_service import client  # noqa: E402
from app.services.retrieval.ranking_service import rerank_documents  # noqa: E402

GOLDEN_PATH = os.path.join("evals", "golden_dataset.json")
RESULTS_PATH = os.path.join("evals", "results", "retrieval_benchmark.json")
K = 5
CANDIDATES = 15          # same as app/agents/nodes/retriever.py
MATCH_THRESHOLD = 0.6


def _trigrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}


def _coverage(context: str, chunks: list[str]) -> float:
    ctx = _trigrams(context)
    if not ctx:
        return 0.0
    pool = set().union(*(_trigrams(c) for c in chunks)) if chunks else set()
    return len(ctx & pool) / len(ctx)


def _first_relevant_rank(contexts: list[str], chunks: list[str]) -> int | None:
    for rank, chunk in enumerate(chunks, start=1):
        if any(_coverage(ctx, [chunk]) >= MATCH_THRESHOLD / 2 for ctx in contexts):
            return rank
    return None


def score(contexts: list[str], chunks: list[str], noisy_flags: list[bool]) -> dict:
    found = [_coverage(ctx, chunks) >= MATCH_THRESHOLD for ctx in contexts]
    rank = _first_relevant_rank(contexts, chunks)
    return {
        "recall": sum(found) / len(contexts),
        "hit": float(any(found)),
        "rr": 1.0 / rank if rank else 0.0,
        "noise": sum(noisy_flags) / len(noisy_flags) if noisy_flags else 0.0,
    }


def search(query_vector: list[float], limit: int) -> list[dict]:
    res = client.query_points(
        collection_name=settings.QDRANT_COLLECTION, query=query_vector, limit=limit, with_payload=True
    )
    return [{"text": p.payload.get("text", ""), "noisy": p.payload.get("source_type") == "noisy"}
            for p in res.points]


def main():
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        samples = json.load(f)["rag_samples"]

    info = client.get_collection(settings.QDRANT_COLLECTION)
    n_noisy = client.count(settings.QDRANT_COLLECTION, count_filter=models.Filter(must=[
        models.FieldCondition(key="source_type", match=models.MatchValue(value="noisy"))])).count
    n_total = info.points_count
    print(f"Corpus: {n_total} chunks ({n_noisy} noisy / {n_total - n_noisy} relevant, "
          f"{n_noisy / max(n_total - n_noisy, 1):.1f}:1)\n")

    rows = []
    for s in samples:
        qv = embed_query(s["question"])
        cands = search(qv, CANDIDATES)
        base = cands[:K]

        t0 = time.perf_counter()
        reranked_texts = rerank_documents(s["question"], [c["text"] for c in cands], top_n=K)
        rerank_ms = (time.perf_counter() - t0) * 1000
        noisy_by_text = {c["text"]: c["noisy"] for c in cands}

        b = score(s["relevant_contexts"], [c["text"] for c in base], [c["noisy"] for c in base])
        r = score(s["relevant_contexts"], reranked_texts, [noisy_by_text[t] for t in reranked_texts])
        rows.append({"id": s["id"], "question": s["question"], "baseline": b, "reranked": r,
                     "rerank_ms": round(rerank_ms, 1)})
        print(f"#{s['id']:>2} recall base={b['recall']:.2f} rerank={r['recall']:.2f} | {s['question'][:60]}")

    def agg(kind: str) -> dict:
        return {m: round(statistics.mean(row[kind][m] for row in rows), 4)
                for m in ("recall", "hit", "rr", "noise")}

    base, rer = agg("baseline"), agg("reranked")
    summary = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "samples": len(rows),
        "corpus": {"total_chunks": n_total, "noisy_chunks": n_noisy, "relevant_chunks": n_total - n_noisy},
        "config": {"k": K, "candidates": CANDIDATES, "match_threshold": MATCH_THRESHOLD,
                   "embedding": "gemini-embedding-2-preview", "reranker": "FlashRank default"},
        "baseline": {"Recall@5": base["recall"], "Hit@5": base["hit"], "MRR@5": base["rr"], "Noise@5": base["noise"]},
        "reranked": {"Recall@5": rer["recall"], "Hit@5": rer["hit"], "MRR@5": rer["rr"], "Noise@5": rer["noise"]},
        "recall_delta_points": round((rer["recall"] - base["recall"]) * 100, 2),
        "recall_delta_relative_pct": round((rer["recall"] - base["recall"]) / base["recall"] * 100, 2)
        if base["recall"] else None,
        "median_rerank_ms": round(statistics.median(r["rerank_ms"] for r in rows), 1),
        "per_sample": rows,
    }
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n            Recall@5  Hit@5  MRR@5  Noise@5")
    for name, m in (("baseline", base), ("reranked", rer)):
        print(f"{name:<10}  {m['recall']:.3f}     {m['hit']:.3f}  {m['rr']:.3f}  {m['noise']:.3f}")
    print(f"\nRecall@5 change: {summary['recall_delta_points']:+.2f} points "
          f"({summary['recall_delta_relative_pct']}% relative). Saved → {RESULTS_PATH}")


if __name__ == "__main__":
    main()
