# ============================================================
# CRITICAL: logfire MUST be configured before ALL other imports
# so that spans from all modules are captured from the start.
# ============================================================
import logfire
import os
from dotenv import load_dotenv

load_dotenv()
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"), send_to_logfire="if-token-present")

# Now safe to import app modules - logfire is already active
from fastapi import FastAPI, Response
from app.agents.graph import rag_agent
from app.guardrails import initialize_rails, guard
from app.services.cache import SEMANTIC_CACHE_ENABLED, semantic_cache

from pydantic import BaseModel
from typing import Optional


# Initialize FastAPI
app = FastAPI(title="Enterprise Agentic RAG API")


@app.on_event("startup")
def startup_event():
    initialize_rails()

class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = "default_user"
    
    
@app.get("/")
def home():
    return {"message": "Enterprise LangGraph RAG API is live."}


@app.get("/cache/stats")
def cache_stats():
    return {"enabled": SEMANTIC_CACHE_ENABLED, **semantic_cache.stats()}


@app.post("/cache/clear")
def cache_clear():
    semantic_cache.clear()
    return {"cleared": True}


@app.get("/graph")
def get_graph_image():
    """
    Returns the Mermaid image of the agent's workflow.
    """
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}
    
    
@app.post("/query")
def query(request: QueryRequest):
    """
    Executes the LangGraph RAG flow with memory using a POST request.
    """
    q = request.q
    thread_id = request.thread_id

    initial_state = {
        "messages": [{"role": "user", "content": q}],
        "current_query": q,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing Graph..."
    }
    
    # Configuration for Memory (Thread ID)
    config = {"configurable": {"thread_id": thread_id}}
    
    try:
        # Gate 1: NeMo Guardrails — blocks off-topic, jailbreaks, and handles dialog
        rail_fired, rail_response = guard(q)
        if rail_fired:
            logfire.info(f"🛡️ Request blocked by guardrails | thread={thread_id}")
            return {
                "question": q,
                "answer": rail_response,
                "thought_process": ["Intent: Guardrails Fired", "Retrieval: Skipped"],
                "status": "Blocked by guardrails.",
                "sources": []
            }

        # Gate 2: Semantic cache — only for the first message of a thread, because
        # follow-ups depend on conversation history the cached answer never saw.
        cache_vec = None
        if SEMANTIC_CACHE_ENABLED:
            snapshot = rag_agent.get_state(config)
            is_fresh_thread = not (snapshot.values or {}).get("messages")
            if is_fresh_thread:
                try:
                    cache_vec = semantic_cache.embed(q)
                    cached, sim, matched_q = semantic_cache.lookup(cache_vec)
                except Exception as e:
                    logfire.warning(f"Semantic cache unavailable, continuing without it: {e}")
                    cache_vec, cached = None, None
                if cached:
                    logfire.info(f"⚡ Semantic cache hit (sim={sim:.3f}) | matched='{matched_q[:80]}'")
                    # Record the exchange in thread memory so follow-ups still work.
                    rag_agent.update_state(config, {"messages": [
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": cached["answer"]},
                    ]})
                    return {
                        "question": q,
                        "answer": cached["answer"],
                        "thought_process": cached["thought_process"] + [f"Cache: Semantic Hit ⚡ (sim {sim:.2f})"],
                        "status": "Semantic cache hit — served without LLM calls.",
                        "sources": cached["sources"],
                        "cache": {"similarity": round(sim, 4), "matched_question": matched_q},
                    }

        # Gate 3: LangGraph RAG pipeline
        # Run the graph synchronously to preserve Logfire context variables
        final_output = rag_agent.invoke(initial_state, config=config)

        result = {
            "question": q,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", [])
        }

        # Only cache grounded technical answers (not conversational/memory replies).
        if cache_vec is not None and "Intent: Technical" in (result["thought_process"] or []):
            semantic_cache.store(q, cache_vec, {
                "answer": result["answer"],
                "thought_process": result["thought_process"],
                "sources": result["sources"],
            })

        return result
    except Exception as e:
        logfire.error(f"❌ Backend Execution Failed: {e}")
        return {
            "question": q,
            "answer": "I apologize, but I encountered an internal error while processing your request. Please try again later.",
            "thought_process": ["Error encountered during execution."],
            "status": "error",
            "sources": []
        }
