"""
Rebuild the Qdrant collection from already-parsed chunks in processed_data/,
optionally topping up the noisy corpus to a fixed noisy:relevant chunk ratio.

Why this exists:
  - Re-parsing DATA/ is slow, and `unstructured` (DOCX/PPTX) can hang on Windows.
    processed_data/ already holds the parsed + chunked output, so we index that directly.
  - The retrieval benchmark (evals/retrieval_benchmark.py) needs a controlled
    distractor ratio. --noisy-ratio 9 parses extra noisy PDF/HTML/TXT files until
    there are exactly 9 noisy chunks for every relevant ("true") chunk.

Usage:
  python -m app.ingestion.reindex_processed --wipe --noisy-ratio 9
"""
import argparse
import glob
import json
import os
import random
import uuid

import logfire
from qdrant_client.http import models

from app.config import settings
from app.ingestion.chunking.splitter import chunk_text
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.text import parse_text
from app.ingestion.processor import PROCESSED_DATA_DIR, qdrant_client, save_processed_locally
from app.services.retrieval.embedding import embed_texts, get_embedding_dim

NOISY_SOURCE_DIR = os.path.join("DATA", "noisy_data")
_PARSERS = {"pdf": parse_pdf, "html": parse_html, "htm": parse_html, "txt": parse_text}


def load_processed(source_type: str) -> list[dict]:
    """
    Return [{'text', 'source', 'source_type'}] for every chunk in processed_data/<source_type>/.
    Chunks saved by the old splitter could be far larger than the 1500-char limit
    (whole PDFs as one chunk), so oversized chunks are re-split on load.
    """
    rows = []
    for path in sorted(glob.glob(os.path.join(PROCESSED_DATA_DIR, source_type, "*.json"))):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for chunk in data["chunks"]:
            for piece in chunk_text(chunk):
                rows.append({"text": piece, "source": data["filename"], "source_type": source_type})
    return rows


def sample_evenly(rows: list[dict], target: int, seed: int = 42) -> list[dict]:
    """Pick `target` rows spread across source files (round-robin), deterministic by seed."""
    by_source: dict[str, list[dict]] = {}
    for r in rows:
        by_source.setdefault(r["source"], []).append(r)
    rng = random.Random(seed)
    sources = sorted(by_source)
    for s in sources:  # sorted, so the sample is identical across runs (needed to resume)
        by_source[s].sort(key=lambda r: r["text"])
        rng.shuffle(by_source[s])
    picked = []
    while len(picked) < target and any(by_source[s] for s in sources):
        for s in sources:
            if by_source[s] and len(picked) < target:
                picked.append(by_source[s].pop())
    return picked


def top_up_noisy(noisy: list[dict], target: int) -> list[dict]:
    """Parse additional noisy files (smallest first) until `target` noisy chunks exist."""
    done = {r["source"] for r in noisy}
    candidates = sorted(
        (f for f in os.listdir(NOISY_SOURCE_DIR)
         if f not in done and f.lower().rsplit(".", 1)[-1] in _PARSERS),
        key=lambda f: os.path.getsize(os.path.join(NOISY_SOURCE_DIR, f)),
    )
    for filename in candidates:
        if len(noisy) >= target:
            break
        try:
            text = _PARSERS[filename.lower().rsplit(".", 1)[-1]](os.path.join(NOISY_SOURCE_DIR, filename))
        except Exception as e:
            logfire.warning(f"Skipping {filename}: {e}")
            continue
        chunks = chunk_text(text) if text and text.strip() else []
        if not chunks:
            continue
        save_processed_locally(
            {"filename": filename, "source_type": "noisy", "chunks": chunks}, "noisy", filename
        )
        noisy.extend({"text": c, "source": filename, "source_type": "noisy"} for c in chunks)
        print(f"  + {filename}: {len(chunks)} chunks (noisy total {len(noisy)}/{target})")
    return sample_evenly(noisy, target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wipe", action="store_true", help="drop and recreate the collection first")
    ap.add_argument("--noisy-ratio", type=float, default=None,
                    help="index exactly N noisy chunks per relevant chunk (tops up from DATA/noisy_data)")
    args = ap.parse_args()

    true_rows = load_processed("true")
    noisy_rows = load_processed("noisy")
    if args.noisy_ratio is not None:
        target = int(round(len(true_rows) * args.noisy_ratio))
        noisy_rows = top_up_noisy(noisy_rows, target)
    rows = true_rows + noisy_rows
    print(f"Indexing {len(true_rows)} relevant + {len(noisy_rows)} noisy = {len(rows)} chunks "
          f"(ratio {len(noisy_rows) / max(len(true_rows), 1):.1f}:1)")

    col = settings.QDRANT_COLLECTION
    if args.wipe and qdrant_client.collection_exists(col):
        qdrant_client.delete_collection(col)
    if not qdrant_client.collection_exists(col):
        qdrant_client.create_collection(
            collection_name=col,
            vectors_config=models.VectorParams(size=get_embedding_dim(), distance=models.Distance.COSINE),
        )
    # Qdrant Cloud (strict mode) refuses filters on unindexed payload fields.
    qdrant_client.create_payload_index(col, field_name="source_type",
                                       field_schema=models.PayloadSchemaType.KEYWORD)

    # Deterministic IDs make the run resumable: chunks already in Qdrant are skipped, and
    # each batch is upserted as soon as it is embedded, so a quota error loses nothing.
    for r in rows:
        r["_id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{r['source']}|{r['text']}"))
    existing: set[str] = set()
    for i in range(0, len(rows), 256):
        ids = [r["_id"] for r in rows[i:i + 256]]
        existing.update(str(p.id) for p in qdrant_client.retrieve(col, ids=ids, with_payload=False))
    todo = [r for r in rows if r["_id"] not in existing]
    print(f"{len(existing)} already indexed, {len(todo)} to embed.")

    batch = 50
    for i in range(0, len(todo), batch):
        chunk_rows = todo[i:i + batch]
        vectors = embed_texts([r["text"] for r in chunk_rows])
        points = [
            models.PointStruct(id=r["_id"], vector=v, payload={k: r[k] for k in ("text", "source", "source_type")})
            for r, v in zip(chunk_rows, vectors)
        ]
        for j in range(0, len(points), 10):  # ~0.6 MB per request
            qdrant_client.upsert(collection_name=col, points=points[j:j + 10])
        print(f"  upserted {min(i + batch, len(todo))}/{len(todo)}")
    print(f"Done. Collection '{col}' now has {qdrant_client.count(col).count} points.")


if __name__ == "__main__":
    main()
