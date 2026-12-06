"""LangSmith observability configuration, run metadata, and trace payload helpers for ANRI."""

from dataclasses import dataclass
import logging
import os
from typing import Any, Dict, List, Optional

from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import configure as ls_configure
from langsmith import utils as ls_utils
from langsmith.run_helpers import get_current_run_tree

from config import Settings, get_settings

logger = logging.getLogger(__name__)

_PLACEHOLDER_KEYS = {"", "your_langsmith_api_key_here"}
_TRACED_USAGE_KEYS = ("input_tokens", "output_tokens", "total_tokens")


@dataclass(frozen=True)
class LangSmithStatus:
    """Effective runtime LangSmith configuration resolved from env and Settings."""

    enabled: bool
    project: str
    environment: str
    endpoint: str
    background: bool
    reason: str = "ok"


def _is_placeholder_key(value: Optional[str]) -> bool:
    return (value or "").strip().lower() in _PLACEHOLDER_KEYS


def _active_llm_model(settings: Settings) -> str:
    if settings.LLM_PROVIDER.lower() == "gemini":
        return settings.GEMINI_MODEL
    return settings.GROQ_MODEL


def _resolve_langsmith_status(settings: Optional[Settings] = None) -> tuple[LangSmithStatus, str]:
    """Resolve effective LangSmith configuration without mutating global process state."""
    cfg = settings or get_settings()

    env_name = (
        os.environ.get("ANRI_ENV")
        or getattr(cfg, "ANRI_ENV", "development")
        or "development"
    ).strip()

    tracing_env = (
        os.environ.get("LANGSMITH_TRACING")
        or os.environ.get("LANGCHAIN_TRACING_V2")
        or os.environ.get("LANGCHAIN_TRACING")
    )
    raw_enabled = bool(getattr(cfg, "LANGSMITH_TRACING", False)) or (
        str(tracing_env or "").strip().lower() == "true"
    )

    api_key = (
        getattr(cfg, "LANGSMITH_API_KEY", None)
        or os.environ.get("LANGCHAIN_API_KEY")
        or ""
    ).strip()

    project = (
        os.environ.get("HOSTED_LANGSERVE_PROJECT_NAME")
        or (
            getattr(cfg, "LANGSMITH_PROJECT", None)
            if os.environ.get("LANGSMITH_PROJECT")
            else None
        )
        or os.environ.get("LANGCHAIN_PROJECT")
        or getattr(cfg, "LANGSMITH_PROJECT", None)
        or "anri-rag"
    ).strip() or "anri-rag"

    endpoint = (
        (
            getattr(cfg, "LANGSMITH_ENDPOINT", None)
            if os.environ.get("LANGSMITH_ENDPOINT")
            else None
        )
        or os.environ.get("LANGCHAIN_ENDPOINT")
        or getattr(cfg, "LANGSMITH_ENDPOINT", None)
        or "https://api.smith.langchain.com"
    ).strip()

    bg_env = os.environ.get("LANGSMITH_TRACING_BACKGROUND") or os.environ.get(
        "LANGCHAIN_CALLBACKS_BACKGROUND"
    )
    background = (
        str(bg_env).strip().lower() != "false"
        if bg_env is not None
        else bool(getattr(cfg, "LANGSMITH_TRACING_BACKGROUND", True))
    )

    reason = "ok"
    enabled = raw_enabled
    if enabled and _is_placeholder_key(api_key):
        enabled = False
        reason = "missing_or_placeholder_api_key"
    elif not enabled:
        reason = "disabled"

    status = LangSmithStatus(
        enabled=enabled,
        project=project,
        environment=env_name,
        endpoint=endpoint,
        background=background,
        reason=reason,
    )
    return status, api_key


def get_langsmith_status(settings: Optional[Settings] = None) -> LangSmithStatus:
    """Return effective LangSmith status for telemetry endpoints without side effects."""
    status, _ = _resolve_langsmith_status(settings)
    return status


def configure_langsmith(settings: Optional[Settings] = None) -> LangSmithStatus:
    """Sync LangSmith settings to process env and SDK context for local and deployed runs.

    Respects deployment-injected environment variables (`LANGSMITH_*` and legacy
    `LANGCHAIN_*`) first, falling back to `.env`-backed `Settings` values. Clears
    `langsmith.utils` env caches so startup ordering never hides `.env` settings.
    """
    cfg = settings or get_settings()
    status, api_key = _resolve_langsmith_status(cfg)

    if status.reason == "missing_or_placeholder_api_key":
        logger.warning(
            "[Observability] LANGSMITH_TRACING=true, but LANGSMITH_API_KEY is missing or "
            "still a placeholder. Disabling LangSmith uploads to protect request reliability."
        )

    os.environ["LANGSMITH_PROJECT"] = status.project
    os.environ["LANGSMITH_ENDPOINT"] = status.endpoint
    os.environ["LANGSMITH_TRACING_BACKGROUND"] = "true" if status.background else "false"
    os.environ["LANGCHAIN_CALLBACKS_BACKGROUND"] = "true" if status.background else "false"

    if status.enabled:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = api_key
    else:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

    ls_utils.get_env_var.cache_clear()
    ls_utils.get_tracer_project.cache_clear()

    if status.enabled:
        ls_configure(
            enabled=True,
            project_name=status.project,
            tags=[f"env:{status.environment}", "app:anri"],
            metadata={
                "app": "anri",
                "environment": status.environment,
                "collection": cfg.QDRANT_COLLECTION_NAME,
            },
        )
    else:
        ls_configure(enabled=None)

    return status


def build_langgraph_run_config(
    settings: Optional[Settings] = None,
    run_name: str = "anri-rag-query",
    extra_tags: Optional[List[str]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build standard LangGraph RunnableConfig tags and metadata for trace filtering."""
    cfg = settings or get_settings()
    env_name = (
        os.environ.get("ANRI_ENV")
        or getattr(cfg, "ANRI_ENV", "development")
        or "development"
    ).strip()

    tags = [
        f"env:{env_name}",
        f"llm:{cfg.LLM_PROVIDER.lower()}",
        f"emb:{cfg.EMBEDDING_PROVIDER.lower()}",
    ]
    if getattr(cfg, "USE_RERANKER", True):
        tags.append(f"reranker:{getattr(cfg, 'RERANKER_PROVIDER', 'jina').lower()}")
    if extra_tags:
        for tag in extra_tags:
            if tag and tag not in tags:
                tags.append(tag)

    metadata: Dict[str, Any] = {
        "app": "anri",
        "environment": env_name,
        "llm_provider": cfg.LLM_PROVIDER.lower(),
        "llm_model": _active_llm_model(cfg),
        "embedding_provider": cfg.EMBEDDING_PROVIDER.lower(),
        "reranker_enabled": bool(getattr(cfg, "USE_RERANKER", True)),
        "collection": cfg.QDRANT_COLLECTION_NAME,
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    return {
        "run_name": run_name,
        "tags": tags,
        "metadata": metadata,
    }


def flush_langsmith_traces() -> None:
    """Flush queued background LangSmith trace batches before process exit."""
    try:
        wait_for_all_tracers()
    except Exception as e:
        logger.warning(f"[Observability] Failed to flush LangSmith traces on shutdown: {e}")


def _normalize_usage(usage: Any) -> Dict[str, int]:
    """Map Groq/OpenAI, Gemini, or normalized token dicts to LangSmith usage_metadata."""
    if not isinstance(usage, dict):
        return {}
    key_map = (
        ("input_tokens", ("input_tokens", "prompt_tokens", "promptTokenCount")),
        ("output_tokens", ("output_tokens", "completion_tokens", "candidatesTokenCount")),
        ("total_tokens", ("total_tokens", "totalTokenCount")),
    )
    normalized: Dict[str, int] = {}
    for target_key, aliases in key_map:
        for alias in aliases:
            value = usage.get(alias)
            if isinstance(value, (int, float)):
                normalized[target_key] = int(value)
                break
    return normalized


def attach_llm_trace_metadata(
    provider: str,
    model: str,
    temperature: Optional[float] = None,
    json_mode: Optional[bool] = None,
    usage: Optional[Dict[str, Any]] = None,
) -> None:
    """Attach standardized provider, model, and token counts to the active LLM RunTree."""
    run_tree = get_current_run_tree()
    if run_tree is None:
        return

    meta: Dict[str, Any] = {
        "ls_provider": provider,
        "ls_model_name": model,
    }
    if temperature is not None:
        meta["ls_temperature"] = temperature
    if json_mode is not None:
        meta["json_mode"] = json_mode
    run_tree.add_metadata(meta)

    clean_usage = _normalize_usage(usage)
    if clean_usage:
        run_tree.set(usage_metadata=clean_usage)


def join_stream_tokens(tokens: List[Any]) -> str:
    """Combine streamed token deltas into one cohesive output string for LangSmith."""
    return "".join(str(token) for token in tokens if token is not None)


def format_llm_inputs(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Convert raw LLMClient arguments into LangSmith chat-message format."""
    if not isinstance(inputs, dict):
        return {"raw": inputs}

    messages: List[Dict[str, Any]] = []
    system_prompt = inputs.get("system_prompt")
    prompt = inputs.get("prompt")
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if prompt is not None:
        messages.append({"role": "user", "content": prompt})

    formatted: Dict[str, Any] = {"messages": messages}
    if "json_mode" in inputs:
        formatted["json_mode"] = inputs["json_mode"]
    if inputs.get("temperature") is not None:
        formatted["temperature"] = inputs["temperature"]
    return formatted


def format_embedding_inputs(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize embedding inputs to prevent large bulk-ingestion trace bloat."""
    if not isinstance(inputs, dict):
        return {"raw": inputs}

    texts = inputs.get("texts")
    if isinstance(texts, list):
        preview = [str(t)[:240] for t in texts[:3]]
        text_summary: Any = {
            "count": len(texts),
            "preview": preview,
        }
    elif "text" in inputs:
        text_summary = str(inputs.get("text", ""))[:400]
    else:
        text_summary = None

    return {
        "is_query": bool(inputs.get("is_query", False)),
        "input": text_summary,
    }


def format_embedding_outputs(output: Any) -> Dict[str, Any]:
    """Summarize embedding float arrays as shape telemetry instead of raw floats."""
    if isinstance(output, list):
        if output and isinstance(output[0], list):
            return {"count": len(output), "dim": len(output[0])}
        return {"dim": len(output)}
    return {"output_type": type(output).__name__}


def format_retriever_inputs(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Strip large float vectors and duplicate chunk payloads from retriever trace inputs."""
    if not isinstance(inputs, dict):
        return {"raw": inputs}

    formatted: Dict[str, Any] = {}
    for key, value in inputs.items():
        if key == "query_vector" and isinstance(value, list):
            formatted["query_vector"] = f"<vector dim={len(value)}>"
        elif key == "chunks" and isinstance(value, list):
            formatted["candidates"] = [
                {
                    "id": getattr(c, "id", None),
                    "score": getattr(c, "score", None),
                    "source_file": (getattr(c, "metadata", None) or {}).get("source_file"),
                }
                for c in value
            ]
        else:
            formatted[key] = value
    return formatted


def serialize_retrieved_chunks(chunks: Any) -> Any:
    """Format DocumentChunk lists as LangSmith Document dicts for Retriever UI rendering."""
    if not isinstance(chunks, list):
        return chunks

    serialized: List[Dict[str, Any]] = []
    for chunk in chunks:
        if hasattr(chunk, "text"):
            meta = dict(getattr(chunk, "metadata", None) or {})
            meta.setdefault("id", getattr(chunk, "id", None))
            if getattr(chunk, "score", None) is not None:
                meta["cosine_score"] = getattr(chunk, "score", None)
            serialized.append(
                {
                    "page_content": getattr(chunk, "text", ""),
                    "type": "Document",
                    "metadata": meta,
                }
            )
        else:
            serialized.append(chunk)
    return serialized
