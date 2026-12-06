"""Reranker subsystem backed by Jina AI Reranker API.

Implements stage two of the retrieval pipeline:
1. Receives candidate chunks from vector search (e.g., Top-15 from Qdrant).
2. Computes listwise relevance scores between the query and each chunk text.
3. Annotates each DocumentChunk metadata with `rerank_score`.
4. Sorts descending and prunes to Top-N (e.g., Top-5).
"""

import logging
import math
import re
import threading
import time
from typing import Any, Dict, List, Optional

import httpx
from langsmith import traceable

from schemas import DocumentChunk
from config import get_settings
from observability import format_retriever_inputs, serialize_retrieved_chunks

logger = logging.getLogger(__name__)

_RERANKER_LOCK = threading.RLock()
_GLOBAL_RERANKER: Optional[Any] = None


def _heuristic_rerank_chunks(
    query: str,
    chunks: List[DocumentChunk],
    limit: int,
) -> List[DocumentChunk]:
    """Deterministic keyword-density reranker for offline / unit test resilience."""
    query_words = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 2]
    if not query_words:
        return chunks[:limit]

    scored_chunks = []
    for c in chunks:
        text_lower = c.text.lower()
        term_hits = sum(text_lower.count(qw) for qw in query_words)
        matched_unique = sum(1 for qw in query_words if qw in text_lower)
        pseudo_score = (matched_unique * 1.5) + (min(term_hits, 10) * 0.2)

        if c.metadata is None:
            c.metadata = {}
        c.metadata["rerank_score"] = round(pseudo_score, 4)
        scored_chunks.append(c)

    scored_chunks.sort(
        key=lambda c: (c.metadata or {}).get("rerank_score", 0.0),
        reverse=True,
    )
    return scored_chunks[:limit]


class JinaReranker:
    """Thread-safe cloud reranker calling Jina AI's `/v1/rerank` endpoint."""

    _BATCH_SIZE = 64
    _RETRYABLE_STATUS = {429, 500, 502, 503, 504}

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
    ):
        settings = get_settings()
        self.provider = "jina"
        self.device = "api"
        self.api_key = (api_key if api_key is not None else settings.JINA_API_KEY) or ""
        self.model_name = model_name or getattr(settings, "JINA_RERANKER_MODEL", "jina-reranker-v3.5")
        self.base_url = (base_url or settings.JINA_API_BASE_URL).rstrip("/")
        self.timeout = timeout or settings.JINA_TIMEOUT_SECONDS
        self._client_lock = threading.RLock()
        self._client: Optional[httpx.Client] = None

    def _get_client(self) -> httpx.Client:
        """Return a pooled httpx client reused across rerank requests."""
        with self._client_lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.Client(timeout=self.timeout)
            return self._client

    def warmup(self) -> None:
        """No-op for cloud API reranking; kept for interface compatibility."""
        return None

    @traceable(
        run_type="retriever",
        name="JinaReranker.rerank",
        process_inputs=format_retriever_inputs,
        process_outputs=serialize_retrieved_chunks,
    )
    def rerank(
        self,
        query: str,
        chunks: List[DocumentChunk],
        top_n: Optional[int] = None,
    ) -> List[DocumentChunk]:
        """Score candidate chunks via Jina `/v1/rerank` and return top_n sorted descending."""
        if not chunks or not query:
            return chunks

        settings = get_settings()
        limit = top_n if top_n is not None else settings.RETRIEVAL_TOP_K
        api_key = self.api_key.strip()

        if not api_key:
            if settings.ALLOW_MOCK_FALLBACK:
                logger.warning("[JinaReranker] No JINA_API_KEY; using heuristic rerank (ALLOW_MOCK_FALLBACK=True).")
                return _heuristic_rerank_chunks(query, chunks, limit)
            raise ValueError(
                "[JinaReranker] JINA_API_KEY is not configured and ALLOW_MOCK_FALLBACK=False."
            )

        try:
            scored_pairs: List[tuple[int, float]] = []
            for start in range(0, len(chunks), self._BATCH_SIZE):
                batch = chunks[start : start + self._BATCH_SIZE]
                batch_scores = self._call_jina_rerank(query=query, batch=batch, api_key=api_key)
                for local_idx, score in batch_scores:
                    scored_pairs.append((start + local_idx, score))

            for global_idx, score in scored_pairs:
                chunk = chunks[global_idx]
                if chunk.metadata is None:
                    chunk.metadata = {}
                chunk.metadata["rerank_score"] = round(score, 4)

            scored_pairs.sort(key=lambda item: item[1], reverse=True)
            return [chunks[idx] for idx, _ in scored_pairs[:limit]]
        except Exception as e:
            if settings.ALLOW_MOCK_FALLBACK:
                logger.warning(f"[JinaReranker] API call failed ({e}). ALLOW_MOCK_FALLBACK=True: using heuristic rerank.")
                return _heuristic_rerank_chunks(query, chunks, limit)
            raise RuntimeError(f"[JinaReranker] Rerank API call failed: {e}") from e

    def _call_jina_rerank(
        self,
        query: str,
        batch: List[DocumentChunk],
        api_key: str,
    ) -> List[tuple[int, float]]:
        """Invoke Jina `/v1/rerank` for up to 64 candidates and validate all result indices."""
        url = f"{self.base_url}/rerank"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "query": query,
            "documents": [c.text for c in batch],
            "return_documents": False,
        }
        client = self._get_client()

        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                response = client.post(url, headers=headers, json=payload)
                if response.status_code in self._RETRYABLE_STATUS and attempt < 2:
                    retry_after = float(response.headers.get("retry-after", 1.0 * (attempt + 1)))
                    time.sleep(min(retry_after, 5.0))
                    continue
                response.raise_for_status()
                body = response.json()
                return self._parse_validated_results(body, batch_size=len(batch))
            except (httpx.TimeoutException, httpx.TransportError) as err:
                last_err = err
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise
            except httpx.HTTPStatusError as err:
                detail = err.response.text[:300] if err.response is not None else str(err)
                raise RuntimeError(f"HTTP {err.response.status_code}: {detail}") from err

        raise RuntimeError(str(last_err or "Jina rerank request failed"))

    def _parse_validated_results(self, body: Dict[str, Any], batch_size: int) -> List[tuple[int, float]]:
        """Validate all returned index/score pairs before mutating chunk metadata."""
        results = body.get("results")
        if not isinstance(results, list) or not results:
            raise ValueError("Jina rerank response missing non-empty 'results' list.")

        seen_indices = set()
        parsed: List[tuple[int, float]] = []
        for item in results:
            if not isinstance(item, dict):
                raise ValueError("Invalid rerank result entry in Jina response.")
            idx = item.get("index")
            score = item.get("relevance_score")
            if not isinstance(idx, int) or idx < 0 or idx >= batch_size:
                raise ValueError(f"Out-of-range rerank index {idx} for batch size {batch_size}.")
            if idx in seen_indices:
                raise ValueError(f"Duplicate rerank index {idx} returned by Jina API.")
            if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                raise ValueError(f"Non-finite relevance_score {score} returned by Jina API.")
            seen_indices.add(idx)
            parsed.append((idx, float(score)))
        return parsed


def get_reranker():
    """Return the thread-safe singleton instance of the configured reranker."""
    global _GLOBAL_RERANKER
    if _GLOBAL_RERANKER is None:
        with _RERANKER_LOCK:
            if _GLOBAL_RERANKER is None:
                settings = get_settings()
                provider = getattr(settings, "RERANKER_PROVIDER", "jina").lower()
                if provider == "jina":
                    _GLOBAL_RERANKER = JinaReranker()
                else:
                    raise ValueError(
                        f"Unsupported RERANKER_PROVIDER '{settings.RERANKER_PROVIDER}'. "
                        "Only 'jina' is supported."
                    )
    return _GLOBAL_RERANKER
