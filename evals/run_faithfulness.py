"""
Headless RAGAS Faithfulness run against the live API (no Streamlit needed).

  1. Sends every rag_sample question in evals/golden_dataset.json to POST /query
     (fresh thread each) and captures the FULL answer and the retrieved sources.
  2. Scores RAGAS Faithfulness with the Groq judge (JUDGE_GROQ key, evals/metrics.JUDGE_MODEL)
     in two modes:
       project : response truncated to 300 chars, 2 contexts x 300 chars — identical to
                 evals/metrics.py, so numbers are comparable with the Streamlit eval app
       full    : full response vs all retrieved contexts the LLM actually saw

Faithfulness = share of claims in the answer that are supported by the given contexts.

Usage (API must be running on :8000):
  python -m evals.run_faithfulness                 # both modes
  python -m evals.run_faithfulness --mode project
Writes evals/results/faithfulness.json
"""
import argparse
import asyncio
import json
import os
import statistics
import time
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

from evals.metrics import CONTEXT_LIMIT, CONTEXT_TRUNCATE, GROQ_BASE_URL, JUDGE_MODEL
from evals.pipeline import RESPONSE_TRUNCATE, load_golden_dataset

load_dotenv()

API_URL = os.getenv("EVAL_API_URL", "http://localhost:8000/query")
RESULTS_PATH = os.path.join("evals", "results", "faithfulness.json")
QUERY_DELAY_S = 10      # between /query calls — Groq free-tier TPM
JUDGE_DELAY_S = 30      # between judged samples — judge key TPM


def collect() -> list[dict]:
    samples = load_golden_dataset()["rag_samples"]
    out = []
    for i, s in enumerate(samples):
        r = requests.post(API_URL, json={"q": s["question"], "thread_id": f"faith-{int(time.time())}-{i}"},
                          timeout=180)
        r.raise_for_status()
        d = r.json()
        sources = [c.removeprefix("CONTENT: ") for c in (d.get("sources") or [])]
        out.append({"id": s["id"], "question": s["question"], "answer": d.get("answer") or "",
                    "contexts": sources, "status": d.get("status")})
        print(f"  query {i + 1}/{len(samples)}: {len(out[-1]['answer'])} chars, {len(sources)} ctx | {d.get('status')}")
        if i < len(samples) - 1:
            time.sleep(QUERY_DELAY_S)
    return out


def _inputs(row: dict, mode: str) -> dict:
    if mode == "project":
        return {"user_input": row["question"], "response": row["answer"][:RESPONSE_TRUNCATE],
                "retrieved_contexts": [c[:CONTEXT_TRUNCATE] for c in row["contexts"][:CONTEXT_LIMIT]]}
    return {"user_input": row["question"], "response": row["answer"], "retrieved_contexts": row["contexts"]}


async def judge(rows: list[dict], mode: str) -> list[float | None]:
    client = AsyncOpenAI(api_key=os.getenv("JUDGE_GROQ") or os.getenv("GROQ_API_KEY"), base_url=GROQ_BASE_URL)
    # gpt-oss is a reasoning model: hidden reasoning tokens count toward max_tokens, and the
    # RAGAS default (1024) truncates the JSON on long answers → "json_validate_failed".
    metric = Faithfulness(llm=llm_factory(JUDGE_MODEL, provider="openai", client=client,
                                          max_tokens=6000, temperature=0))
    scores = []
    for i, row in enumerate(rows):
        if not row["answer"] or not row["contexts"]:
            scores.append(None)
            print(f"  [{mode}] #{row['id']}: skipped (no answer/contexts)")
            continue
        for attempt in range(3):
            try:
                res = await metric.ascore(**_inputs(row, mode))
                scores.append(round(float(res.value), 4))
                break
            except Exception as e:
                if attempt == 2:
                    print(f"  [{mode}] #{row['id']}: judge failed: {str(e)[:150]}")
                    scores.append(None)
                else:
                    await asyncio.sleep(60)
        print(f"  [{mode}] #{row['id']}: faithfulness={scores[-1]}")
        if i < len(rows) - 1:
            await asyncio.sleep(JUDGE_DELAY_S)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["project", "full", "both"], default="both")
    ap.add_argument("--reuse", action="store_true",
                    help="re-judge the answers saved in the last results file instead of querying the API")
    args = ap.parse_args()
    modes = ["project", "full"] if args.mode == "both" else [args.mode]

    if args.reuse:
        with open(RESULTS_PATH, encoding="utf-8") as f:
            rows = [{k: v for k, v in r.items() if not k.startswith("faithfulness_")}
                    for r in json.load(f)["per_sample"]]
        print(f"Phase 1 — reusing {len(rows)} saved answers from {RESULTS_PATH}")
    else:
        print("Phase 1 — querying live API")
        rows = collect()

    summary = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "judge_model": JUDGE_MODEL, "samples": len(rows), "modes": {}}
    for mode in modes:
        print(f"Phase 2 — RAGAS Faithfulness ({mode})")
        scores = asyncio.run(judge(rows, mode))
        for row, sc in zip(rows, scores):
            row[f"faithfulness_{mode}"] = sc
        valid = [s for s in scores if s is not None]
        summary["modes"][mode] = {"mean": round(statistics.mean(valid), 4) if valid else None,
                                  "median": round(statistics.median(valid), 4) if valid else None,
                                  "scored": len(valid), "skipped_or_failed": len(scores) - len(valid)}
    summary["per_sample"] = rows

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    for mode, m in summary["modes"].items():
        print(f"Faithfulness [{mode}]: mean={m['mean']} median={m['median']} "
              f"(scored {m['scored']}/{len(rows)})")
    print(f"Saved → {RESULTS_PATH}")


if __name__ == "__main__":
    main()
