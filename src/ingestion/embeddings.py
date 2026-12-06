"""Dense embedding engines supporting Jina AI API and Google Gemini API.

Defaults to Jina AI (`jina-embeddings-v5-text-small`, 1024 dimensions, normalized for cosine similarity)
with task-specific `retrieval.query` / `retrieval.passage` adapters.
"""

import logging
import math
import threading
import time
from typing import Any, Dict, List, Optional

import httpx
from langsmith import traceable

from config import get_settings
from observability import format_embedding_inputs, format_embedding_outputs

logger = logging.getLogger(__name__)

_GLOBAL_EMBEDDER = None
_EMBEDDER_LOCK = threading.RLock()


class JinaEmbedder:
    """Dense embedding client backed by Jina AI's `/v1/embeddings` endpoint."""

    _BATCH_SIZE = 64
    _RETRYABLE_STATUS = {429, 500, 502, 503, 504}

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        vector_dim: Optional[int] = None,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
    ):
        settings = get_settings()
        self.api_key = (api_key if api_key is not None else settings.JINA_API_KEY) or ""
        self.model = model or settings.JINA_EMBEDDING_MODEL
        self.vector_dim = vector_dim or settings.JINA_EMBEDDING_DIM
        self.base_url = (base_url or settings.JINA_API_BASE_URL).rstrip("/")
        self.timeout = timeout or settings.JINA_TIMEOUT_SECONDS
        self._client_lock = threading.RLock()
        self._client: Optional[httpx.Client] = None

    def _get_client(self) -> httpx.Client:
        """Return a pooled httpx client reused across embedding requests."""
        with self._client_lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.Client(timeout=self.timeout)
            return self._client

    def warmup(self) -> None:
        """No-op for cloud API embeddings; kept for interface compatibility."""
        return None

    def embed_text(self, text: str, is_query: bool = False) -> List[float]:
        """Generate a normalized embedding vector for a single query or passage."""
        return self.embed_batch([text], is_query=is_query)[0]

    @traceable(
        run_type="tool",
        name="JinaEmbedder.embed_batch",
        process_inputs=format_embedding_inputs,
        process_outputs=format_embedding_outputs,
    )
    def embed_batch(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        """Generate embeddings for multiple texts via Jina AI Embeddings API."""
        if not texts:
            return []

        api_key = self.api_key.strip()
        if not api_key:
            raise ValueError(
                "[JinaEmbedder] JINA_API_KEY is not configured. Set JINA_API_KEY in .env to generate embeddings."
            )

        all_vectors: List[List[float]] = []
        try:
            for start in range(0, len(texts), self._BATCH_SIZE):
                batch = texts[start : start + self._BATCH_SIZE]
                all_vectors.extend(self._call_jina_batch(batch, is_query=is_query, api_key=api_key))
            return all_vectors
        except Exception as e:
            raise RuntimeError(f"[JinaEmbedder] Embedding API call failed: {e}") from e

    def _build_payload(self, texts: List[str], is_query: bool) -> Dict[str, Any]:
        """Construct request payload matching the selected Jina embedding model family."""
        model_lower = self.model.lower()
        payload: Dict[str, Any] = {
            "model": self.model,
            "input": texts,
            "embedding_type": "float",
            "truncate": True,
        }

        if "v4" not in model_lower:
            payload["normalized"] = True

        if "v2" not in model_lower and "clip-v1" not in model_lower:
            if "code-embeddings" in model_lower:
                payload["task"] = "nl2code.query" if is_query else "nl2code.passage"
            else:
                payload["task"] = "retrieval.query" if is_query else "retrieval.passage"

            if self.vector_dim and "clip-v1" not in model_lower:
                payload["dimensions"] = self.vector_dim

        return payload

    def _call_jina_batch(self, texts: List[str], is_query: bool, api_key: str) -> List[List[float]]:
        """Invoke Jina `/v1/embeddings` with bounded retries and strict vector validation."""
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = self._build_payload(texts, is_query=is_query)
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
                return self._extract_validated_vectors(body, expected_count=len(texts))
            except (httpx.TimeoutException, httpx.TransportError) as err:
                last_err = err
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise
            except httpx.HTTPStatusError as err:
                detail = err.response.text[:300] if err.response is not None else str(err)
                raise RuntimeError(f"HTTP {err.response.status_code}: {detail}") from err

        raise RuntimeError(str(last_err or "Jina embeddings request failed"))

    def _extract_validated_vectors(self, body: Dict[str, Any], expected_count: int) -> List[List[float]]:
        """Sort embedding results by index and verify dimension and finiteness."""
        items = body.get("data", [])
        if len(items) != expected_count:
            raise ValueError(f"Expected {expected_count} embeddings from Jina API, got {len(items)}.")

        sorted_items = sorted(items, key=lambda item: int(item.get("index", 0)))
        vectors: List[List[float]] = []
        for idx, item in enumerate(sorted_items):
            if int(item.get("index", idx)) != idx:
                raise ValueError(f"Malformed embedding indices returned by Jina API: {item.get('index')} != {idx}.")
            vec = item.get("embedding")
            if not isinstance(vec, list) or len(vec) != self.vector_dim:
                actual = len(vec) if isinstance(vec, list) else type(vec).__name__
                raise ValueError(f"Jina embedding dimension mismatch: expected {self.vector_dim}, got {actual}.")
            if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in vec):
                raise ValueError("Jina API returned non-finite embedding values.")
            vectors.append([float(v) for v in vec])
        return vectors


class GeminiEmbedder:
    """Generates dense vector embeddings using Google Gemini API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        vector_dim: Optional[int] = None,
    ):
        settings = get_settings()
        self.api_key = api_key or settings.GEMINI_API_KEY
        self.model = model or settings.GEMINI_EMBEDDING_MODEL
        self.vector_dim = vector_dim or settings.GEMINI_EMBEDDING_DIM
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"

    def embed_text(self, text: str, is_query: bool = False) -> List[float]:
        """Generate embedding for a single text chunk."""
        return self.embed_batch([text])[0]

    @traceable(
        run_type="tool",
        name="GeminiEmbedder.embed_batch",
        process_inputs=format_embedding_inputs,
        process_outputs=format_embedding_outputs,
    )
    def embed_batch(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        if not texts:
            return []

        if not (self.api_key or "").strip():
            raise ValueError("[GeminiEmbedder] GEMINI_API_KEY is not configured. Cannot generate embeddings.")

        try:
            return self._call_gemini_batch(texts)
        except Exception as e:
            raise RuntimeError(f"[GeminiEmbedder] Live API call failed: {e}.") from e

    def _call_gemini_batch(self, texts: List[str]) -> List[List[float]]:
        """Call Google Gemini batchEmbedContents endpoint via httpx using secure HTTP headers."""
        url = f"{self.base_url}/models/{self.model}:batchEmbedContents"
        api_key = (self.api_key or "").strip()
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }
        requests_payload = [
            {
                "model": f"models/{self.model}",
                "content": {"parts": [{"text": t}]},
                "outputDimensionality": self.vector_dim,
            }
            for t in texts
        ]
        payload = {"requests": requests_payload}

        with httpx.Client(timeout=30.0) as client:
            response = client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
            embeddings_data = data.get("embeddings", [])
            return [item["values"] for item in embeddings_data]


def get_embedder():
    """Return the thread-safe singleton instance of the configured embedding provider."""
    global _GLOBAL_EMBEDDER
    if _GLOBAL_EMBEDDER is None:
        with _EMBEDDER_LOCK:
            if _GLOBAL_EMBEDDER is None:
                settings = get_settings()
                provider = settings.EMBEDDING_PROVIDER.lower()
                if provider == "jina":
                    _GLOBAL_EMBEDDER = JinaEmbedder()
                elif provider == "gemini":
                    _GLOBAL_EMBEDDER = GeminiEmbedder()
                else:
                    raise ValueError(
                        f"Unsupported EMBEDDING_PROVIDER '{settings.EMBEDDING_PROVIDER}'. "
                        "Supported providers: 'jina', 'gemini'."
                    )
    return _GLOBAL_EMBEDDER
