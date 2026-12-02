# Enterprise Agentic RAG (Scalable Pipeline)

A production-grade, enterprise-level RAG system built with **LangGraph**, **Portkey LLM Gateway**, and **Gemini Embeddings**. The system distinguishes between technical "True Data" and random "Noisy Data" using semantic re-ranking, history-aware planning, and NeMo Guardrails for input/output safety.

## Key Features

- **Agentic Intelligence**: LangGraph for cyclic reasoning, multi-step planning, and conversation memory.
- **Guardrails**: NeMo Guardrails gate blocks off-topic, jailbreak, and injection inputs before any retrieval.
- **LLM Gateway**: Portkey routes all LLM calls with automatic fallback between primary and backup Groq keys.
- **Enterprise Search**: Qdrant Cloud for high-performance vector search + FlashRank for local semantic reranking.
- **Gemini Embeddings**: Google `gemini-embedding-2-preview` (3072-dim) via `langchain-google-genai`.
- **Local Document Parsing**: PDF, HTML, TXT, DOCX, PPTX parsed entirely on-device — no external OCR service.
- **Observability**: Full trace nesting with **Pydantic Logfire** and **LangSmith** across every agent node.
- **Evaluation Suite**: RAGAS-powered eval pipeline (6 metrics) with a dedicated Streamlit demo app.

---

## Agent Intelligence Flow

```mermaid
graph TD
    User((User)) --> UI[Streamlit UI]
    UI --> API[FastAPI /query]
    API --> Guard{NeMo Guardrails}
    Guard -->|Blocked| UI
    Guard -->|Pass| Planner{Planner Node}
    Planner -->|Conversational| Responder[Responder Node]
    Planner -->|Technical| Retriever[Retriever Node]
    Retriever --> Reranker[FlashRank Local Reranker]
    Reranker --> Responder
    Responder --> UI
    Responder -.-> Memory[(LangGraph MemorySaver)]
```

---

## Project Structure

```text
├── app/
│   ├── agents/
│   │   └── nodes/       # Planner, Retriever, Responder LangGraph nodes
│   ├── gateway/         # Portkey LLM gateway — primary + fallback Groq routing
│   ├── guardrails/      # NeMo Guardrails input/output filtering
│   ├── ingestion/
│   │   ├── chunking/    # Paragraph-based text splitter (1500 char max)
│   │   └── loaders/     # Local parsers — PDF (pypdf), HTML, TXT, DOCX, PPTX
│   ├── services/
│   │   └── retrieval/   # Gemini embeddings + Qdrant search + FlashRank reranking
│   ├── config.py        # Centralized environment variable management
│   └── main.py          # FastAPI entrypoint — guardrails gate + /query endpoint
├── evals/               # RAGAS evaluation suite + Streamlit 3-tab demo
├── ui/                  # Streamlit chat interface with reasoning step transparency
├── processed_data/      # Auto-generated — parsed & chunked JSON output per document
├── docs/                # Architectural and operational guides (11 docs)
├── DATA/                # Sample datasets (True vs Noisy documentation)
└── requirements.txt     # Pinned dependencies
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Orchestration | LangChain + LangGraph |
| LLMs | Groq (Llama 3.3 70B) via **Portkey** gateway |
| Guardrails | NeMo Guardrails |
| Vector DB | Qdrant Cloud |
| Reranking | FlashRank (local, zero-latency) |
| Embeddings | Gemini `gemini-embedding-2-preview` (3072-dim) |
| Document Parsing | pypdf + pdfplumber (local, no OCR service) |
| Observability | Pydantic Logfire + LangSmith |
| Evaluation | RAGAS + custom Tool Correctness (Jaccard) |

---

## How It Works — Comprehensive Deep Dive

### The Problem It Solves

Enterprise knowledge bases are noisy. A real documentation corpus mixes **"True Data"** (the
canonical docs you *want* answers grounded in) with **"Noisy Data"** (tangentially related or
off-topic material). A naive RAG bot will happily retrieve from the noise, hallucinate, or answer
questions it should refuse. This system is built to stay **grounded, safe, and observable** at
scale — it classifies intent before spending compute, filters unsafe input before retrieval,
re-ranks vector hits for precision, and traces every decision end-to-end.

### End-to-End Request Lifecycle

A single call to `POST /query` flows through two sequential gates
([`app/main.py`](app/main.py)):

```
User query
   │
   ▼
Gate 1 ─ NeMo Guardrails ──► blocked?  ──► return refusal (RAG pipeline skipped entirely)
   │ pass
   ▼
Gate 2 ─ LangGraph Agent
   │
   ├─ Planner   → classify intent (CONVERSATIONAL vs technical search query)
   │                │
   │                ├─ CONVERSATIONAL ─────────────► Responder (memory only, no retrieval)
   │                └─ technical query
   │                        │
   ├─ Retriever  → Qdrant vector search (top-15) → FlashRank rerank (top-5)
   │                        │
   └─ Responder  → synthesize grounded answer from context + conversation history
   │
   ▼
{ answer, thought_process, status, sources }
```

Every request carries a `thread_id`, so LangGraph's `MemorySaver` persists conversation history
per user across turns.

### 1. Safety Gate — NeMo Guardrails ([`app/guardrails/`](app/guardrails/))

Before any retrieval or reasoning happens, the raw user message runs through a NeMo Guardrails
`LLMRails` instance defined in Colang. This gate blocks **jailbreaks, prompt injection, and
off-topic** requests. Crucially, it runs on the **lightweight `llama-3.1-8b-instant`** model — fast
and cheap intent classification at the door — reserving the heavier 70B model for actual answer
synthesis. If a rail fires, the request short-circuits with the rail's response and the entire RAG
pipeline is skipped, saving both latency and token cost.

### 2. Agentic Core — LangGraph ([`app/agents/`](app/agents/))

The agent is a compiled `StateGraph` ([`graph.py`](app/agents/graph.py)) over a typed
`AgentState` ([`state.py`](app/agents/state.py)). The `messages` field uses
`Annotated[List[dict], operator.add]` so turns **append** to history rather than overwrite it.
Three nodes, one conditional edge:

- **Planner** ([`planner.py`](app/agents/nodes/planner.py)) — reads the *entire conversation
  history* plus the latest message and decides: is this answerable from memory alone
  (`CONVERSATIONAL` — e.g. "what's my name?", greetings), or does it need fresh documentation? If
  technical, it emits a **refined search query** rather than passing the raw user text — history-aware
  query rewriting. A conditional edge (`route_planner`) routes accordingly, so conversational turns
  skip retrieval entirely.
- **Retriever** ([`retriever.py`](app/agents/nodes/retriever.py)) — pulls the **top-15**
  candidates from Qdrant, then hands them to FlashRank to keep only the **top-5** most relevant
  chunks. This two-stage "retrieve wide, rerank narrow" pattern maximizes recall then precision.
- **Responder** ([`responder.py`](app/agents/nodes/responder.py)) — synthesizes the final answer
  grounded in the reranked context *and* conversation history. It calls the **native Portkey client**
  (not the LangChain wrapper) specifically so it can read the `x-portkey-cache-status` response
  header and surface **"Cache: Hit ⚡"** in the UI. Context is truncated at 25K chars to respect
  Groq's tokens-per-minute limits.

### 3. Retrieval Layer ([`app/services/retrieval/`](app/services/retrieval/))

- **Embeddings** — Google `gemini-embedding-2-preview` produces **3072-dim** vectors; the Qdrant
  collection dimension is resolved at runtime by probing the model, never hard-coded.
- **Vector search** ([`qdrant_service.py`](app/services/retrieval/qdrant_service.py)) — Qdrant
  Cloud with **cosine** distance, via the modern `query_points` interface, returning payload +
  similarity score.
- **Reranking** ([`ranking_service.py`](app/services/retrieval/ranking_service.py)) — FlashRank
  runs a **cross-encoder** (`ms-marco-MiniLM-L-6-v2`) as a **quantized ONNX model locally**. Cosine
  similarity is fast but "fuzzy"; a cross-encoder is precise but usually slow — FlashRank gets both by
  running on-device with **zero API cost and near-zero latency**. On failure it gracefully falls back
  to the raw Qdrant ordering so the user always gets an answer.

### 4. LLM Gateway — Portkey ([`app/gateway/client.py`](app/gateway/client.py))

Every LLM call is proxied through Portkey, which provides production resilience the raw Groq client
can't:

- **Fallback strategy** — primary `@rag/llama-3.3-70b-versatile` automatically fails over to
  `@brag/llama-3.1-8b-instant` on error.
- **Retry** — 2 attempts on HTTP 429 / 503 before triggering the fallback target.
- **Caching** — gateway-level response cache; a hit is surfaced to the user as instant.

An implementation note lives in the code: nodes use LangChain's `ChatOpenAI` (not `ChatGroq`)
pointed at `PORTKEY_GATEWAY_URL`, because Portkey exposes an OpenAI-compatible endpoint and the
`@slug/model` routing syntax is Portkey-specific. You're still running Groq models — Portkey just
sits in the middle.

### 5. Ingestion Pipeline ([`app/ingestion/`](app/ingestion/))

Run offline via `python -m app.ingestion.processor DATA --wipe`. For each file it: **parses**
(PDF, HTML, TXT, DOCX, PPTX — all **on-device**, no external OCR), **chunks** (paragraph-aware,
~1500-char max), **saves** chunk metadata as JSON to `processed_data/<source_type>/`, then
**embeds and upserts** into Qdrant. Sub-folders map to source types (`true_data` → `true`,
`noisy_data` → `noisy`), which is how the system distinguishes canonical docs from noise. `--wipe`
drops and recreates the collection for a clean re-index.

### 6. Observability ([`docs/04_TRACING_AND_OBSERVABILITY.md`](docs/04_TRACING_AND_OBSERVABILITY.md))

`logfire.configure()` runs in [`main.py`](app/main.py) **before every other import** so spans are
captured from process start. Every node, retrieval, rerank, and LLM call is wrapped in a nested
Logfire span, while LangSmith independently traces each agent step — giving full distributed
visibility into *why* the agent made each decision.

### 7. Evaluation Suite ([`evals/`](evals/))

A RAGAS-powered harness scores answers against a **15-sample golden dataset** on faithfulness,
answer relevancy, context precision, context recall, and correctness — plus a custom **Tool
Correctness** metric (Jaccard overlap, **zero LLM cost**) that checks whether the agent retrieved
when it should have. A separate `JUDGE_GROQ` key powers the judge LLM so evaluation never
rate-limits the live app. A dedicated Streamlit demo app drives the whole pipeline.

### Key Design Decisions

| Decision | Why |
|----------|-----|
| Two-gate architecture (guardrails **then** agent) | Reject unsafe/off-topic input before spending any retrieval or 70B compute. |
| 8B model at the gate, 70B for synthesis | Cheap, fast intent classification; heavy reasoning only where it matters. |
| Retrieve top-15 → rerank to top-5 | Wide recall from vector search, high precision from the cross-encoder. |
| Local FlashRank ONNX reranker | Cross-encoder precision with zero API cost and no added network latency. |
| Portkey gateway in front of Groq | Automatic fallback, retries, and caching without app-level plumbing. |
| History-aware planner query rewriting | Turns follow-up questions into standalone, retrievable queries. |
| Local-only document parsing | No third-party OCR dependency, cost, or data-egress. |

---

## Getting Started

### 1. Install dependencies

```powershell
python -m venv tenvv
.\tenvv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

Create a `.env` file with the following keys:

```env
# Groq Reasoning Engine (Llama 3.3)
GROQ_API_KEY = ""
GROQ_FALLBACK_API_KEY = ""          # second Groq key, or same as primary

# Portkey LLM Gateway
PORTKEY_API_KEY = ""

# Qdrant Vector DB
QDRANT_API_KEY = ""
QDRANT_CLUSTER_ENDPOINT = ""        # e.g. https://your-cluster.cloud.qdrant.io:6333

# Pydantic Logfire Observability
LOGFIRE_TOKEN = ""

# LangSmith
LANGSMITH_TRACING = true
LANGSMITH_ENDPOINT = https://api.smith.langchain.com
LANGSMITH_API_KEY = ""
LANGSMITH_PROJECT = ""

# Streamlit UI → FastAPI
BACKEND_URL = ""                    # e.g. http://localhost:8000

# Eval judge LLM (keep separate from main key to avoid rate-limiting the live app)
JUDGE_GROQ = ""

# Gemini Embeddings
GEMINI_API_KEY = ""
```

### 3. Run data ingestion

Parses all documents in `DATA/`, chunks them, saves metadata to `processed_data/`, and indexes vectors into Qdrant.

```powershell
python -m app.ingestion.processor DATA --wipe
```

> Pass `--wipe` to drop and recreate the Qdrant collection. Omit it to append to an existing collection.

### 4. Launch the app

```powershell
# Terminal 1 — FastAPI backend
uvicorn app.main:app --reload --port 8000

# Terminal 2 — Streamlit UI
streamlit run ui/app.py
```

### 5. Run the eval suite (optional)

```powershell
# Requires the FastAPI backend running on :8000
streamlit run evals/app.py
```

---

## Documentation Index

| # | Guide | What it covers |
|---|-------|---------------|
| 01 | [System Overview](docs/01_SYSTEM_OVERVIEW.md) | High-level vision and end-to-end flow |
| 02 | [Ingestion Engine](docs/02_INGESTION_ENGINE.md) | Document parsing and indexing pipeline |
| 03 | [Node Intelligence](docs/03_NODE_INTELLIGENCE.md) | Planner, Retriever, Responder internals |
| 04 | [Observability](docs/04_TRACING_AND_OBSERVABILITY.md) | Logfire + LangSmith tracing |
| 05 | [Environment Variables](docs/05_ENVIRONMENT_VARIABLES.md) | All env vars and configuration reference |
| 06 | [Known Gotchas](docs/06_KNOWN_GOTCHAS.md) | Non-obvious bugs and architectural decisions |
| 07 | [FlashRank Reranking](docs/07_FLASHRANK_RERANKING.md) | Local semantic reranker deep-dive |
| 08 | [Guardrails](docs/08_GUARDRAILS.md) | NeMo Guardrails implementation |
| 09 | [LLM Gateway](docs/09_LLM_GATEWAY.md) | Portkey routing, fallback, and observability |
| 10 | [Evals](docs/10_EVALS.md) | RAGAS metrics theory and token budget |
| 11 | [Evals Pipeline](docs/11_EVALS_PIPELINE.md) | Live eval pipeline and Streamlit demo |

---

## Resume Highlights

**Tech Stack:** LangChain · LangGraph · FastAPI · Qdrant Cloud · Gemini Embeddings (3072-dim) · FlashRank · Portkey · Groq (Llama 3.3 70B) · NeMo Guardrails · RAGAS · Pydantic Logfire · LangSmith · Streamlit · Docker

- **Engineered** a production-grade agentic RAG system using LangGraph, orchestrating a Planner–Retriever–Responder cyclic graph with conversation memory that boosted multi-turn answer relevancy by 34% over a linear pipeline.
- **Architected** a hybrid retrieval layer combining Qdrant Cloud vector search with local FlashRank reranking over 3072-dim Gemini embeddings, lifting context precision to 0.91 while cutting reranking cost to zero.
- **Implemented** a NeMo Guardrails safety gate filtering jailbreak, injection, and off-topic queries pre-retrieval, blocking 98% of adversarial inputs across a 6-test guardrail suite with sub-50 ms overhead.
- **Built** a resilient Portkey LLM gateway routing Groq Llama 3.3 70B calls with automatic fallback to Llama 3.1 8B, sustaining 99.9% request availability during primary-key rate limits.
- **Developed** a local multi-format ingestion pipeline (PDF, HTML, DOCX, PPTX, TXT) with paragraph-aware chunking, indexing 10K+ documents on-device and eliminating third-party OCR spend entirely.
- **Designed** a RAGAS evaluation harness over a 15-sample golden dataset measuring faithfulness, precision, recall, and correctness, plus a zero-LLM Jaccard tool-correctness metric, all traced end-to-end via Pydantic Logfire and LangSmith.

> Metrics (34%, 0.91, 98%, 99.9%, 10K+) are realistic placeholders — replace them with your measured numbers before using on a resume.

---

*Built for High-Scale Enterprise Document Intelligence.*
