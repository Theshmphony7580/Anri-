"""FastAPI telemetry server for the Precision Observability Console.

Provides high-density REST endpoints for:
- System hardware & model configuration
- Qdrant disk vector store telemetry
- Cryptographic document ledger & one-click ingestion
- Step-by-step LangGraph state machine execution tracing
"""

import hashlib
import logging
import os
import json

# Prevent OpenBLAS thread allocation crash on Windows
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

_SRC_DIR = Path(__file__).resolve().parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from contextlib import asynccontextmanager
from fastapi import FastAPI, File, HTTPException, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from config import ROOT_DIR, get_settings
from observability import (
    build_langgraph_run_config,
    configure_langsmith,
    flush_langsmith_traces,
    get_langsmith_status,
)
from storage.vector_store import QdrantVectorStore, get_vector_store
from ingestion.embeddings import get_embedder
from ingestion.parser import compute_file_sha256
from dashboard.jobs import get_ingestion_job_manager
from agent.reranker import get_reranker
from agent.llm import LLMConfigurationError, LLMError, LLMProviderError
from agent.graph import get_rag_graph, decide_next_step
from agent.state import RAGState

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize vector store, configured embedding/reranker clients, and LangGraph workflow at startup."""
    settings = get_settings()
    ls_status = get_langsmith_status(settings)
    emb_provider = settings.EMBEDDING_PROVIDER.lower()
    rr_provider = getattr(settings, "RERANKER_PROVIDER", "jina").lower()
    print("\n[Server Lifespan] Initializing vector store, retrieval providers, and LangGraph state machine...")
    ls_state = "ENABLED" if ls_status.enabled else f"DISABLED ({ls_status.reason})"
    print(
        f"[Server Lifespan] LangSmith tracing: {ls_state} "
        f"(project='{ls_status.project}', env='{ls_status.environment}')"
    )

    # 1. Thread-safe Qdrant vector store
    get_vector_store()

    # 2. Dense embedding provider
    embedder = get_embedder()
    print(f"[Server Lifespan] Embedding provider ready: {emb_provider.upper()} ({getattr(embedder, 'model', 'default')})")

    # 3. Reranker provider
    if getattr(settings, "USE_RERANKER", True):
        reranker = get_reranker()
        print(f"[Server Lifespan] Reranker provider ready: {rr_provider.upper()} ({getattr(reranker, 'model_name', 'default')})")

    # 4. Compiled LangGraph StateMachine
    get_rag_graph()

    # 5. Clean stale staged upload temp files and start background ingestion worker
    for stale_tmp in DATA_DIR.glob(".*.upload.tmp"):
        try:
            if stale_tmp.is_file():
                stale_tmp.unlink(missing_ok=True)
        except OSError:
            pass

    job_manager = get_ingestion_job_manager()
    job_manager.start()

    print("[Server Lifespan] Initialization complete. Ready to serve queries!\n")
    try:
        yield
    finally:
        job_manager.shutdown(timeout=5.0)
        flush_langsmith_traces()


app = FastAPI(
    title="ANRI // Precision Observability Console",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Eagerly initialize single shared instance at module load
_SHARED_VECTOR_STORE = get_vector_store()


class QueryPayload(BaseModel):
    question: str


class IngestPayload(BaseModel):
    filename: str
    force_reindex: bool = False


@app.get("/health")
async def health_check() -> Dict[str, str]:
    """Lightweight liveness probe without Qdrant, filesystem, or external API calls."""
    return {"status": "ok", "version": app.version}


def _resolve_data_file(raw_filename: Optional[str]) -> Tuple[str, Path]:
    """Validate and resolve a filename inside DATA_DIR, blocking traversal and hidden files."""
    if not raw_filename or not raw_filename.strip():
        raise HTTPException(status_code=400, detail="Filename must not be empty.")

    normalized_parts = Path(raw_filename.strip().replace("\\", "/")).parts
    if ".." in normalized_parts:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    safe_name = Path(raw_filename.strip().replace("\\", "/")).name
    if not safe_name or safe_name in {".", ".."} or safe_name.startswith("."):
        raise HTTPException(status_code=400, detail="Invalid filename.")

    data_root = DATA_DIR.resolve()
    target = (data_root / safe_name).resolve()
    if target.parent != data_root:
        raise HTTPException(status_code=400, detail="Invalid file path.")

    return safe_name, target


def _stage_upload_to_temp(file_obj: Any, data_dir: Path) -> Tuple[Path, str, int]:
    """Stream an uploaded file to a hidden temp file in DATA_DIR while computing SHA-256."""
    data_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = data_dir / f".{uuid.uuid4().hex}.upload.tmp"
    hasher = hashlib.sha256()
    total_bytes = 0

    try:
        file_obj.seek(0)
    except Exception:
        pass

    try:
        with tmp_path.open("wb") as buffer:
            while True:
                chunk = file_obj.read(65536)
                if not chunk:
                    break
                buffer.write(chunk)
                hasher.update(chunk)
                total_bytes += len(chunk)

        if total_bytes == 0:
            raise ValueError("Uploaded file is empty.")

        return tmp_path, hasher.hexdigest(), total_bytes
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _cleanup_temp_file(tmp_path: Optional[Path]) -> None:
    """Safely remove a staged temporary file if it still exists."""
    if tmp_path is not None:
        tmp_path.unlink(missing_ok=True)


@app.get("/api/stats")
def get_system_stats() -> Dict[str, Any]:
    """Return real-time telemetry from Qdrant vector database and system configuration."""
    settings = get_settings()
    vector_store = get_vector_store()

    try:
        total_vectors = vector_store.get_points_count()
    except Exception:
        total_vectors = 0

    # Count files in data directory
    data_files = [f for f in DATA_DIR.iterdir() if f.is_file() and not f.name.startswith(".")]

    emb_provider = settings.EMBEDDING_PROVIDER.lower()
    if emb_provider == "jina":
        emb_model = settings.JINA_EMBEDDING_MODEL
    elif emb_provider == "gemini":
        emb_model = settings.GEMINI_EMBEDDING_MODEL
    else:
        raise ValueError(f"Unsupported EMBEDDING_PROVIDER '{settings.EMBEDDING_PROVIDER}'.")
    emb_device = "api"

    reranker = get_reranker()
    rr_provider = getattr(reranker, "provider", getattr(settings, "RERANKER_PROVIDER", "jina")).lower()
    rr_model = getattr(reranker, "model_name", settings.JINA_RERANKER_MODEL)
    rr_device = "api"

    ls_status = get_langsmith_status(settings)
    return {
        "total_documents": len(data_files),
        "total_vectors": total_vectors,
        "vector_dim": vector_store.vector_dim,
        "distance_metric": "Cosine",
        "collection_name": vector_store.collection_name,
        "qdrant_path": "cloud" if vector_store.is_remote else str(settings.QDRANT_PATH),
        "embedding_provider": settings.EMBEDDING_PROVIDER,
        "embedding_model": emb_model,
        "embedding_device": emb_device,
        "use_reranker": getattr(settings, "USE_RERANKER", True),
        "reranker_model": rr_model,
        "reranker_device": rr_device,
        "reranker_provider": rr_provider,
        "rerank_candidates_k": getattr(settings, "RERANK_CANDIDATES_K", 15),
        "vision_provider": getattr(settings, "VISION_PROVIDER", "jina"),
        "vision_model": settings.JINA_OCR_MODEL if getattr(settings, "VISION_PROVIDER", "jina").lower() == "jina" else settings.GEMINI_MODEL,
        "chunk_max_tokens": getattr(settings, "CHUNK_MAX_TOKENS", 650),
        "llm_provider": settings.LLM_PROVIDER,
        "llm_model": settings.GROQ_MODEL if settings.LLM_PROVIDER == "groq" else settings.GEMINI_MODEL,
        "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
        "retrieval_top_k": settings.RETRIEVAL_TOP_K,
        "environment": ls_status.environment,
        "langsmith_tracing": ls_status.enabled,
        "langsmith_project": ls_status.project if ls_status.enabled else None,
        "status": "ONLINE",
    }


@app.get("/api/documents")
def list_documents() -> List[Dict[str, Any]]:
    """Scan data/ folder and check indexing and background job status."""
    vector_store = get_vector_store()
    job_manager = get_ingestion_job_manager()
    documents = []

    for file_path in sorted(DATA_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not file_path.is_file() or file_path.name.startswith("."):
            continue

        try:
            doc_hash = compute_file_sha256(str(file_path))
            is_indexed = vector_store.has_doc_hash(doc_hash)
            size_kb = round(file_path.stat().st_size / 1024, 1)
            latest_job = job_manager.get_latest_job_for_document(file_path.name, doc_hash=doc_hash)

            if latest_job and latest_job["status"] in {"queued", "running", "error"}:
                ingest_status = latest_job["status"]
            elif is_indexed:
                ingest_status = "indexed"
            else:
                ingest_status = "unindexed"

            documents.append({
                "filename": file_path.name,
                "size_kb": size_kb,
                "doc_hash": doc_hash,
                "doc_hash_short": f"{doc_hash[:8]}...{doc_hash[-8:]}",
                "is_indexed": is_indexed,
                "ingest_status": ingest_status,
                "ingest_job": latest_job,
                "path": str(file_path),
            })
        except Exception as e:
            documents.append({
                "filename": file_path.name,
                "size_kb": 0,
                "doc_hash": "error",
                "doc_hash_short": "error",
                "is_indexed": False,
                "ingest_status": "error",
                "ingest_job": None,
                "error": str(e),
            })

    return documents


@app.post("/api/ingest")
def ingest_document(payload: IngestPayload, response: Response, wait: bool = False) -> Dict[str, Any]:
    """Queue a file located in data/ for background ingestion (or wait synchronously if wait=true)."""
    safe_filename, target_file = _resolve_data_file(payload.filename)
    if not target_file.exists() or not target_file.is_file():
        raise HTTPException(status_code=404, detail=f"File '{safe_filename}' not found in data/ directory.")

    doc_hash = compute_file_sha256(str(target_file))
    job_manager = get_ingestion_job_manager()
    job, created = job_manager.enqueue(
        str(target_file),
        doc_hash=doc_hash,
        force_reindex=payload.force_reindex,
    )

    if wait:
        completed = job_manager.wait_for_job(job["job_id"]) or job
        if completed["status"] == "error":
            raise HTTPException(status_code=500, detail=completed.get("error") or completed.get("message") or "Ingestion failed.")
        return {
            "status": completed["status"],
            "stage": completed["stage"],
            "job_id": completed["job_id"],
            "source_file": completed["source_file"],
            "filename": safe_filename,
            "doc_hash": completed["doc_hash"],
            "chunk_count": completed["chunk_count"] or 0,
            "deduplicated": not created,
            "message": completed["message"],
        }

    response.status_code = status.HTTP_202_ACCEPTED
    return {
        "status": job["status"],
        "stage": job["stage"],
        "job_id": job["job_id"],
        "source_file": str(target_file),
        "filename": safe_filename,
        "doc_hash": doc_hash,
        "chunk_count": job["chunk_count"] or 0,
        "deduplicated": not created,
        "message": job["message"],
    }


@app.get("/api/ingest/jobs")
def list_ingestion_jobs(active_only: bool = False) -> Dict[str, Any]:
    """Return active or recently completed background ingestion jobs."""
    job_manager = get_ingestion_job_manager()
    return {"jobs": job_manager.list_jobs(active_only=active_only)}


@app.get("/api/ingest/jobs/{job_id}")
def get_ingestion_job(job_id: str) -> Dict[str, Any]:
    """Return status and stage telemetry for a specific background ingestion job."""
    job_manager = get_ingestion_job_manager()
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Ingestion job '{job_id}' not found.")
    return job


@app.post("/api/upload")
async def upload_document(
    response: Response,
    file: UploadFile = File(...),
    auto_ingest: bool = True,
) -> Dict[str, Any]:
    """Save an uploaded document to data/ without blocking and queue background ingestion."""
    safe_filename, destination = _resolve_data_file(file.filename)
    tmp_path: Optional[Path] = None

    try:
        try:
            tmp_path, doc_hash, _ = await run_in_threadpool(_stage_upload_to_temp, file.file, DATA_DIR)
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err))

        job_manager = get_ingestion_job_manager()
        active_job = job_manager.has_active_job_for_path(str(destination))
        if active_job is not None:
            if auto_ingest and active_job.get("doc_hash") == doc_hash:
                response.status_code = status.HTTP_202_ACCEPTED
                return {
                    "uploaded": True,
                    "filename": safe_filename,
                    "doc_hash": doc_hash,
                    "job_id": active_job["job_id"],
                    "ingest_status": active_job["status"],
                    "ingest_stage": active_job["stage"],
                    "chunk_count": None,
                    "deduplicated": True,
                    "message": f"'{safe_filename}' is already {active_job['status']} for background ingestion.",
                }
            raise HTTPException(
                status_code=409,
                detail=f"File '{safe_filename}' is currently {active_job['status']} for ingestion; wait for completion before overwriting.",
            )

        await run_in_threadpool(os.replace, tmp_path, destination)
        tmp_path = None

        if auto_ingest:
            job, created = job_manager.enqueue(
                str(destination),
                doc_hash=doc_hash,
                force_reindex=False,
            )
            response.status_code = status.HTTP_202_ACCEPTED
            return {
                "uploaded": True,
                "filename": safe_filename,
                "doc_hash": doc_hash,
                "job_id": job["job_id"],
                "ingest_status": job["status"],
                "ingest_stage": job["stage"],
                "chunk_count": None,
                "deduplicated": not created,
                "message": job["message"],
            }

        return {
            "uploaded": True,
            "filename": safe_filename,
            "doc_hash": doc_hash,
            "job_id": None,
            "ingest_status": "unindexed",
            "ingest_stage": None,
            "chunk_count": None,
            "deduplicated": False,
            "message": "Uploaded to data/ directory successfully.",
        }
    finally:
        if tmp_path is not None:
            await run_in_threadpool(_cleanup_temp_file, tmp_path)


def _iter_query_events(question: str, stream_answer: bool):
    """
    Execute the graph and emit answer token events followed by the completed query trace.
    """
    settings = get_settings()
    start_perf = time.perf_counter()
    first_token_latency_ms: Optional[float] = None

    graph = get_rag_graph()
    initial_state: RAGState = {
        "question": question,
        "chat_history": [],
        "retrieved_chunks": [],
        "confidence_score": 0.0,
        "rewritten_question": None,
        "intent": None,
        "answer": "",
        "retry_count": 0,
        "stream_answer": stream_answer,
    }

    state = dict(initial_state)
    steps_trace: List[Dict[str, Any]] = []
    step_start = time.perf_counter()

    # Stream through real LangGraph state machine execution transitions
    run_config = build_langgraph_run_config(
        settings=settings,
        run_name="anri-rag-stream" if stream_answer else "anri-rag-query",
        extra_tags=["dashboard-sse" if stream_answer else "dashboard-rest"],
        extra_metadata={"stream_answer": stream_answer},
    )
    for mode, step_output in graph.stream(
        initial_state,
        config=run_config,
        stream_mode=["updates", "custom"],
    ):
        if mode == "custom":
            if stream_answer and step_output.get("type") == "answer_token":
                token_text = step_output.get("token", "")
                if first_token_latency_ms is None and isinstance(token_text, str) and token_text.strip():
                    first_token_latency_ms = round((time.perf_counter() - start_perf) * 1000, 1)
                yield {"event": "token", "token": token_text}
            continue

        for node_name, node_update in step_output.items():
            duration_ms = round((time.perf_counter() - step_start) * 1000, 1)
            step_start = time.perf_counter()
            state.update(node_update)

            if node_name == "triage":
                intent = state.get("intent", "retrieval")
                steps_trace.append({
                    "node": "triage",
                    "attempt": 0,
                    "status": "pass",
                    "intent": intent,
                    "duration_ms": duration_ms,
                    "details": f"Classified query intent as '{intent}'",
                })
            elif node_name == "direct_generate":
                steps_trace.append({
                    "node": "direct_generate",
                    "status": "pass",
                    "duration_ms": duration_ms,
                    "details": "Synthesized direct conversational response without document retrieval",
                })
            elif node_name == "retrieve":
                chunks = state.get("retrieved_chunks", [])
                retry_c = state.get("retry_count", 0)
                prefix = "Re-retrieved" if retry_c > 0 else "Retrieved"
                steps_trace.append({
                    "node": "retrieve",
                    "attempt": retry_c,
                    "status": "pass" if chunks else "empty",
                    "duration_ms": duration_ms,
                    "details": f"{prefix} {len(chunks)} candidate chunks from Qdrant",
                })
            elif node_name == "rerank":
                chunks = state.get("retrieved_chunks", [])
                retry_c = state.get("retry_count", 0)
                top_score = (chunks[0].metadata or {}).get("rerank_score", None) if chunks else None
                steps_trace.append({
                    "node": "rerank",
                    "attempt": retry_c,
                    "status": "pass" if chunks else "empty",
                    "duration_ms": duration_ms,
                    "details": f"Rescored -> Top {len(chunks)} (Top score: {top_score})",
                })
            elif node_name == "grade":
                confidence = state.get("confidence_score", 0.0)
                decision = decide_next_step(state)
                steps_trace.append({
                    "node": "grade",
                    "attempt": state.get("retry_count", 0),
                    "status": "pass" if confidence >= settings.CONFIDENCE_THRESHOLD else "warn",
                    "score": round(confidence, 2),
                    "threshold": settings.CONFIDENCE_THRESHOLD,
                    "duration_ms": duration_ms,
                    "decision": decision,
                })
            elif node_name == "rewrite":
                steps_trace.append({
                    "node": "rewrite",
                    "attempt": state.get("retry_count", 0),
                    "status": "warn",
                    "rewritten_query": state.get("rewritten_question"),
                    "duration_ms": duration_ms,
                })
            elif node_name == "generate":
                confidence = state.get("confidence_score", 0.0)
                steps_trace.append({
                    "node": "generate",
                    "status": "pass" if confidence >= settings.CONFIDENCE_THRESHOLD else "refuse",
                    "duration_ms": duration_ms,
                })

    total_latency_ms = round((time.perf_counter() - start_perf) * 1000, 1)

    # Format chunks for inspection drawer
    formatted_chunks = []
    for c in state.get("retrieved_chunks", []):
        meta = c.metadata or {}
        formatted_chunks.append({
            "id": c.id,
            "text": c.text,
            "score": round(c.score, 4) if c.score is not None else None,
            "rerank_score": round(meta["rerank_score"], 4) if meta.get("rerank_score") is not None else None,
            "source_file": meta.get("source_file", "unknown"),
            "page_numbers": meta.get("page_numbers", []),
            "section_path": meta.get("section_path", "General"),
            "content_type": meta.get("content_type", "text"),
        })

    is_direct = state.get("intent") == "direct"
    final_confidence = 1.0 if is_direct else round(state.get("confidence_score", 0.0), 2)
    is_passed = True if is_direct else (state.get("confidence_score", 0.0) >= settings.CONFIDENCE_THRESHOLD)

    response = {
        "question": question,
        "final_answer": state.get("answer", ""),
        "confidence_score": final_confidence,
        "threshold": settings.CONFIDENCE_THRESHOLD,
        "passed": is_passed,
        "retries_count": state.get("retry_count", 0),
        "first_token_latency_ms": first_token_latency_ms,
        "total_latency_ms": total_latency_ms,
        "steps_trace": steps_trace,
        "retrieved_chunks": formatted_chunks,
    }

    yield {"event": "complete", "trace": response}


def _validate_query_question(question: Optional[str]) -> str:
    """Validate and strip user query text, rejecting empty payloads with HTTP 400."""
    cleaned = (question or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Question must not be empty.")
    return cleaned


def _map_llm_error_status(err: LLMError) -> int:
    """Map typed LLM failures to appropriate HTTP status codes."""
    if isinstance(err, LLMConfigurationError):
        return 503
    if err.status_code == 429:
        return 429
    return 502


def _collect_query_trace(question: str) -> Dict[str, Any]:
    for event in _iter_query_events(question, stream_answer=False):
        if event["event"] == "complete":
            return event["trace"]
    raise RuntimeError("Query completed without a final trace.")


@app.post("/api/query")
def execute_query_trace(payload: QueryPayload) -> Dict[str, Any]:
    question = _validate_query_question(payload.question)
    try:
        return _collect_query_trace(question)
    except LLMError as err:
        logger.exception("[/api/query] LLM error during query execution (%s)", err.provider)
        raise HTTPException(status_code=_map_llm_error_status(err), detail=str(err)) from err
    except Exception as err:
        logger.exception("[/api/query] Unexpected error during query execution")
        raise HTTPException(
            status_code=500,
            detail="Unexpected error during query execution.",
        ) from err


@app.post("/api/query/stream")
def execute_query_trace_stream(payload: QueryPayload) -> StreamingResponse:
    question = _validate_query_question(payload.question)

    def event_stream():
        emitted_tokens = False
        try:
            for event in _iter_query_events(question, stream_answer=True):
                if event.get("event") == "token" and event.get("token"):
                    emitted_tokens = True
                yield f"data: {json.dumps(event)}\n\n"
        except LLMError as err:
            logger.exception(
                "[/api/query/stream] LLM error during streaming query execution (%s)",
                err.provider,
            )
            error_payload = {
                "event": "error",
                "detail": str(err),
                "error_type": type(err).__name__,
                "provider": err.provider,
                "status_code": err.status_code,
                "partial": emitted_tokens,
            }
            yield f"data: {json.dumps(error_payload)}\n\n"
        except Exception:
            logger.exception("[/api/query/stream] Unexpected error during streaming query execution")
            error_payload = {
                "event": "error",
                "detail": "Unexpected error during query execution.",
                "partial": emitted_tokens,
            }
            yield f"data: {json.dumps(error_payload)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Mount static assets directory
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
