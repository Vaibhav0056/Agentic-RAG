"""
In-process semantic answer cache.

Portkey's gateway cache (app/gateway/client.py) is exact-match: it only hits when the full
prompt — including retrieved context and history — is byte-identical. This cache sits in
front of the LangGraph pipeline and matches *meaning*: "How do I install Metrics Server?"
and "How can I set up the Kubernetes Metrics Server?" resolve to the same cached answer,
skipping the planner + responder LLM calls and the Qdrant/FlashRank retrieval.

Safety rules (enforced by the caller in app/main.py):
  - runs AFTER guardrails, so blocked inputs are never served from cache
  - only used for the first message of a thread — follow-ups depend on conversation history
  - only stores answers from successful technical (retrieval) runs

Config (env):
  SEMANTIC_CACHE_ENABLED     "true" / "false"   (default true)
  SEMANTIC_CACHE_THRESHOLD   cosine similarity  (default 0.92)
  SEMANTIC_CACHE_TTL_S       entry lifetime     (default 3600)
  SEMANTIC_CACHE_MAX         max entries        (default 1000, oldest evicted)
"""
import os
import threading
import time
from dataclasses import dataclass, field

import logfire
import numpy as np

from app.services.retrieval.embedding import embed_query


@dataclass
class _Entry:
    question: str
    vector: np.ndarray
    payload: dict
    created: float = field(default_factory=time.time)


class SemanticCache:
    def __init__(self, threshold: float, ttl_s: float, max_entries: int):
        self.threshold = threshold
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._entries: list[_Entry] = []
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _normalise(vec) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32)
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed(self, question: str) -> np.ndarray:
        return self._normalise(embed_query(question))

    def lookup(self, vector: np.ndarray) -> tuple[dict | None, float, str | None]:
        """Return (payload, similarity, matched_question) for the best live entry above threshold."""
        now = time.time()
        with self._lock:
            self._entries = [e for e in self._entries if now - e.created < self.ttl_s]
            if not self._entries:
                self.misses += 1
                return None, 0.0, None
            sims = np.stack([e.vector for e in self._entries]) @ vector
            best = int(np.argmax(sims))
            sim = float(sims[best])
            if sim >= self.threshold:
                self.hits += 1
                e = self._entries[best]
                return e.payload, sim, e.question
            self.misses += 1
            return None, sim, None

    def store(self, question: str, vector: np.ndarray, payload: dict) -> None:
        with self._lock:
            self._entries.append(_Entry(question, vector, payload))
            if len(self._entries) > self.max_entries:
                self._entries = self._entries[-self.max_entries:]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = self.misses = 0

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"entries": len(self._entries), "hits": self.hits, "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
                "threshold": self.threshold}


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


SEMANTIC_CACHE_ENABLED = _env_bool("SEMANTIC_CACHE_ENABLED", True)
semantic_cache = SemanticCache(
    threshold=float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.92")),
    ttl_s=float(os.getenv("SEMANTIC_CACHE_TTL_S", "3600")),
    max_entries=int(os.getenv("SEMANTIC_CACHE_MAX", "1000")),
)
logfire.info(f"Semantic cache {'enabled' if SEMANTIC_CACHE_ENABLED else 'disabled'} "
             f"(threshold={semantic_cache.threshold}).")
