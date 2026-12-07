"""Unified fail-loud LLM inference client supporting Groq and Google Gemini.

Features:
- Pooled thread-safe httpx.Client with bounded retries on transient errors.
- Explicit typed configuration and provider errors without mock fallbacks.
- Strict JSON mode and SSE streaming support for LangGraph execution nodes.
"""

import json
import logging
import math
import re
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import httpx
from langsmith import traceable

from config import get_settings
from observability import attach_llm_trace_metadata, format_llm_inputs, join_stream_tokens

logger = logging.getLogger(__name__)

__all__ = [
    "LLMError",
    "LLMConfigurationError",
    "LLMProviderError",
    "LLMClient",
]

_BEARER_SECRET_RE = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]+")
_GOOG_HEADER_SECRET_RE = re.compile(r"(?i)(x-goog-api-key\s*[:=]\s*)\S+")
_QUERY_SECRET_RE = re.compile(r"(?i)([?&](?:api_)?key=)[^&\s]+")


class LLMError(RuntimeError):
    """Base exception for LLM configuration and provider inference failures."""

    def __init__(
        self,
        message: str,
        provider: str = "",
        status_code: Optional[int] = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


class LLMConfigurationError(LLMError, ValueError):
    """Raised when the LLM provider is unsupported or its API key is missing."""


class LLMProviderError(LLMError):
    """Raised when an upstream LLM provider call fails or returns invalid output."""


class _ModelNotFoundError(Exception):
    """Internal sentinel used for Gemini HTTP 404 model-name fallback."""


def _sanitize_error_detail(
    detail: str,
    secrets: Sequence[Optional[str]] = (),
    max_len: int = 300,
) -> str:
    """Redact credentials and truncate upstream error text safely."""
    sanitized = (detail or "").strip()
    for secret in secrets:
        token = (secret or "").strip()
        if token:
            sanitized = sanitized.replace(token, "[REDACTED]")
    sanitized = _BEARER_SECRET_RE.sub(r"\1[REDACTED]", sanitized)
    sanitized = _GOOG_HEADER_SECRET_RE.sub(r"\1[REDACTED]", sanitized)
    sanitized = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", sanitized)
    if len(sanitized) > max_len:
        return f"{sanitized[:max_len]}..."
    return sanitized or "no error details"


def _compute_retry_delay(
    attempt: int,
    response: Optional[httpx.Response] = None,
    max_delay: float = 5.0,
) -> float:
    """Compute bounded retry backoff in seconds, honoring Retry-After up to max_delay."""
    default_delay = min(1.0 * (attempt + 1), max_delay)
    if response is None:
        return default_delay
    raw_header = response.headers.get("retry-after")
    if raw_header is None:
        return default_delay
    try:
        parsed = float(raw_header.strip())
    except (TypeError, ValueError):
        return default_delay
    if not math.isfinite(parsed) or parsed < 0:
        return default_delay
    return min(parsed, max_delay)


class LLMClient:
    """Unified fail-loud client for invoking Groq or Google Gemini chat inference."""

    _TIMEOUT_SECONDS = 45.0
    _MAX_ATTEMPTS = 3
    _MAX_RETRY_DELAY = 5.0
    _RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
    _GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
    _GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
    _GEMINI_FALLBACK_MODELS = ("gemini-3.6-flash", "gemini-flash-latest", "gemini-1.5-flash")

    def __init__(
        self,
        provider: Optional[str] = None,
        groq_api_key: Optional[str] = None,
        groq_model: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        gemini_model: Optional[str] = None,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        settings = get_settings()
        raw_provider = provider if provider is not None else settings.LLM_PROVIDER
        self.provider = (raw_provider or "").strip().lower()
        self.groq_api_key = groq_api_key if groq_api_key is not None else settings.GROQ_API_KEY
        self.groq_model = (
            (groq_model if groq_model is not None else getattr(settings, "GROQ_MODEL", "qwen/qwen3.8-27b"))
            or "qwen/qwen3.8-27b"
        )
        self.gemini_api_key = gemini_api_key if gemini_api_key is not None else settings.GEMINI_API_KEY
        self.gemini_model = (
            (gemini_model if gemini_model is not None else settings.GEMINI_MODEL)
            or "gemini-3.6-flash"
        )
        self.default_temp = settings.GROQ_TEMPERATURE
        self._client_lock = threading.RLock()
        self._client: Optional[httpx.Client] = http_client
        self._owns_client: bool = http_client is None

    def _get_client(self) -> httpx.Client:
        """Return a thread-safe pooled httpx.Client reused across LLM requests."""
        with self._client_lock:
            if self._client is None:
                self._client = httpx.Client(timeout=self._TIMEOUT_SECONDS)
                self._owns_client = True
            elif self._client.is_closed:
                if self._owns_client:
                    self._client = httpx.Client(timeout=self._TIMEOUT_SECONDS)
                else:
                    raise LLMConfigurationError(
                        "[LLMClient] Injected http_client is closed.",
                        provider=self.provider,
                    )
            return self._client

    def close(self) -> None:
        """Close the internally managed pooled httpx.Client, if owned by this instance."""
        with self._client_lock:
            if self._client is not None and self._owns_client and not self._client.is_closed:
                self._client.close()
            if self._owns_client:
                self._client = None

    def _resolve_provider_config(self) -> Tuple[str, str, str]:
        """Validate active provider and API key, returning (provider, api_key, model)."""
        provider = (self.provider or "").strip().lower()
        if provider == "groq":
            api_key = (self.groq_api_key or "").strip()
            if not api_key:
                raise LLMConfigurationError(
                    "[LLMClient] GROQ_API_KEY is not configured.",
                    provider="groq",
                )
            model = (self.groq_model or "").strip() or "qwen/qwen3.8-27b"
            return "groq", api_key, model

        if provider == "gemini":
            api_key = (self.gemini_api_key or "").strip()
            if not api_key:
                raise LLMConfigurationError(
                    "[LLMClient] GEMINI_API_KEY is not configured.",
                    provider="gemini",
                )
            model = (self.gemini_model or "").strip() or "gemini-3.6-flash"
            return "gemini", api_key, model

        raise LLMConfigurationError(
            f"[LLMClient] Unsupported LLM_PROVIDER '{self.provider}'. "
            "Supported providers: 'groq', 'gemini'.",
            provider=provider or "unknown",
        )

    @traceable(
        run_type="llm",
        name="LLMClient.generate",
        process_inputs=format_llm_inputs,
    )
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        json_mode: bool = False,
        temperature: Optional[float] = None,
    ) -> str:
        """Generate text completion using the configured LLM provider."""
        provider, _, configured_model = self._resolve_provider_config()
        temp = self.default_temp if temperature is None else temperature
        attach_llm_trace_metadata(
            provider=provider,
            model=configured_model,
            temperature=temp,
            json_mode=json_mode,
        )

        if provider == "groq":
            return self._call_groq(prompt, system_prompt, json_mode, temp)
        return self._call_gemini(prompt, system_prompt, json_mode, temp)

    @traceable(
        run_type="llm",
        name="LLMClient.stream",
        process_inputs=format_llm_inputs,
        reduce_fn=join_stream_tokens,
    )
    def stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        json_mode: bool = False,
        temperature: Optional[float] = None,
    ) -> Iterator[str]:
        """Yield generated text incrementally from the configured provider."""
        provider, _, configured_model = self._resolve_provider_config()
        temp = self.default_temp if temperature is None else temperature
        attach_llm_trace_metadata(
            provider=provider,
            model=configured_model,
            temperature=temp,
            json_mode=json_mode,
        )
        return self._stream_provider(provider, prompt, system_prompt, json_mode, temp)

    def _stream_provider(
        self,
        provider: str,
        prompt: str,
        system_prompt: Optional[str],
        json_mode: bool,
        temperature: float,
    ) -> Iterator[str]:
        """Dispatch streaming inference to the validated provider."""
        if provider == "groq":
            yield from self._stream_groq(prompt, system_prompt, json_mode, temperature)
            return
        yield from self._stream_gemini(prompt, system_prompt, json_mode, temperature)

    def _build_groq_request(
        self,
        prompt: str,
        system_prompt: Optional[str],
        json_mode: bool,
        temperature: float,
        stream: bool,
    ) -> Tuple[str, Dict[str, str], Dict[str, Any], str]:
        """Build model name, auth headers, JSON payload, and secret for Groq requests."""
        api_key = (self.groq_api_key or "").strip()
        if not api_key:
            raise LLMConfigurationError(
                "[LLMClient] GROQ_API_KEY is not configured.",
                provider="groq",
            )
        target_model = (self.groq_model or "").strip() or "qwen/qwen3.8-27b"

        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: Dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
        }
        if stream:
            payload["stream"] = True
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        return target_model, headers, payload, api_key

    def _build_gemini_request(
        self,
        prompt: str,
        system_prompt: Optional[str],
        json_mode: bool,
        temperature: float,
    ) -> Tuple[List[str], Dict[str, str], Dict[str, Any], str]:
        """Build candidate model list, headers, JSON payload, and secret for Gemini."""
        api_key = (self.gemini_api_key or "").strip()
        if not api_key:
            raise LLMConfigurationError(
                "[LLMClient] GEMINI_API_KEY is not configured.",
                provider="gemini",
            )
        primary_model = (self.gemini_model or "").strip()
        models_to_try = list(
            dict.fromkeys(m for m in (primary_model, *self._GEMINI_FALLBACK_MODELS) if m)
        )

        payload: Dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        if system_prompt:
            payload["system_instruction"] = {"parts": [{"text": system_prompt}]}
        if json_mode:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }
        return models_to_try, headers, payload, api_key

    def _read_error_body(self, response: httpx.Response, secret: str) -> str:
        """Safely read and sanitize an error HTTP response body."""
        try:
            response.read()
            raw_text = response.text
        except Exception as err:
            raw_text = str(err)
        return _sanitize_error_detail(raw_text, secrets=[secret])

    def _post_json_with_retries(
        self,
        *,
        provider: str,
        model: str,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        secret: str,
        allow_404: bool = False,
    ) -> Dict[str, Any]:
        """Execute a POST JSON request with bounded retries on transient errors."""
        client = self._get_client()

        for attempt in range(self._MAX_ATTEMPTS):
            try:
                response = client.post(url, headers=headers, json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as err:
                safe_msg = _sanitize_error_detail(str(err), secrets=[secret])
                if attempt < self._MAX_ATTEMPTS - 1:
                    delay = _compute_retry_delay(attempt, max_delay=self._MAX_RETRY_DELAY)
                    logger.warning(
                        "[LLMClient] %s (%s) transient error (%s); retrying in %.2fs (attempt %d/%d).",
                        provider,
                        model,
                        safe_msg,
                        delay,
                        attempt + 1,
                        self._MAX_ATTEMPTS,
                    )
                    time.sleep(delay)
                    continue
                raise LLMProviderError(
                    f"{provider.capitalize()} {model} request failed: {safe_msg}",
                    provider=provider,
                    status_code=None,
                    retryable=True,
                ) from err
            except httpx.HTTPError as err:
                safe_msg = _sanitize_error_detail(str(err), secrets=[secret])
                raise LLMProviderError(
                    f"{provider.capitalize()} {model} HTTP client error: {safe_msg}",
                    provider=provider,
                    status_code=None,
                    retryable=False,
                ) from err

            if 200 <= response.status_code < 300:
                try:
                    data = response.json()
                except ValueError as err:
                    detail = _sanitize_error_detail(response.text, secrets=[secret])
                    raise LLMProviderError(
                        f"{provider.capitalize()} {model} returned malformed JSON: {detail}",
                        provider=provider,
                        status_code=response.status_code,
                        retryable=False,
                    ) from err
                if not isinstance(data, dict):
                    raise LLMProviderError(
                        f"{provider.capitalize()} {model} returned unexpected JSON payload.",
                        provider=provider,
                        status_code=response.status_code,
                        retryable=False,
                    )
                return data

            detail = self._read_error_body(response, secret)
            if allow_404 and response.status_code == 404:
                logger.warning(
                    "[LLMClient] %s model '%s' returned HTTP 404: %s",
                    provider,
                    model,
                    detail,
                )
                raise _ModelNotFoundError(detail)

            is_retryable = response.status_code in self._RETRYABLE_STATUS
            if is_retryable and attempt < self._MAX_ATTEMPTS - 1:
                delay = _compute_retry_delay(attempt, response, max_delay=self._MAX_RETRY_DELAY)
                logger.warning(
                    "[LLMClient] %s (%s) HTTP %s; retrying in %.2fs (attempt %d/%d).",
                    provider,
                    model,
                    response.status_code,
                    delay,
                    attempt + 1,
                    self._MAX_ATTEMPTS,
                )
                time.sleep(delay)
                continue

            logger.warning(
                "[LLMClient] %s (%s) failed with HTTP %s: %s",
                provider,
                model,
                response.status_code,
                detail,
            )
            raise LLMProviderError(
                f"{provider.capitalize()} {model} HTTP {response.status_code}: {detail}",
                provider=provider,
                status_code=response.status_code,
                retryable=is_retryable,
            )

        raise LLMProviderError(
            f"{provider.capitalize()} {model} request exhausted retry attempts.",
            provider=provider,
            status_code=None,
            retryable=True,
        )

    def _stream_sse_with_retries(
        self,
        *,
        provider: str,
        model: str,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        secret: str,
        parse_chunk: Callable[[Dict[str, Any]], Iterator[str]],
        allow_404: bool = False,
    ) -> Iterator[str]:
        """Stream SSE chunks with retries strictly before the first emitted token."""
        client = self._get_client()
        emitted = False
        has_non_whitespace = False

        for attempt in range(self._MAX_ATTEMPTS):
            retry_delay: Optional[float] = None
            try:
                with client.stream("POST", url, headers=headers, json=payload) as response:
                    if allow_404 and response.status_code == 404:
                        detail = self._read_error_body(response, secret)
                        logger.warning(
                            "[LLMClient] %s streaming model '%s' returned HTTP 404: %s",
                            provider,
                            model,
                            detail,
                        )
                        raise _ModelNotFoundError(detail)

                    if not (200 <= response.status_code < 300):
                        detail = self._read_error_body(response, secret)
                        is_retryable = response.status_code in self._RETRYABLE_STATUS
                        if is_retryable and attempt < self._MAX_ATTEMPTS - 1:
                            retry_delay = _compute_retry_delay(
                                attempt, response, max_delay=self._MAX_RETRY_DELAY
                            )
                            logger.warning(
                                "[LLMClient] %s (%s) stream HTTP %s; retrying in %.2fs (attempt %d/%d).",
                                provider,
                                model,
                                response.status_code,
                                retry_delay,
                                attempt + 1,
                                self._MAX_ATTEMPTS,
                            )
                        else:
                            logger.warning(
                                "[LLMClient] %s (%s) stream failed with HTTP %s: %s",
                                provider,
                                model,
                                response.status_code,
                                detail,
                            )
                            raise LLMProviderError(
                                f"{provider.capitalize()} {model} HTTP {response.status_code}: {detail}",
                                provider=provider,
                                status_code=response.status_code,
                                retryable=is_retryable,
                            )
                    else:
                        for line in response.iter_lines():
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                break
                            if not data:
                                continue

                            try:
                                chunk = json.loads(data)
                            except ValueError as err:
                                raise LLMProviderError(
                                    f"{provider.capitalize()} {model} stream emitted malformed JSON.",
                                    provider=provider,
                                    status_code=response.status_code,
                                    retryable=False,
                                ) from err

                            if not isinstance(chunk, dict):
                                raise LLMProviderError(
                                    f"{provider.capitalize()} {model} stream emitted unexpected JSON payload.",
                                    provider=provider,
                                    status_code=response.status_code,
                                    retryable=False,
                                )

                            if chunk.get("error"):
                                err_detail = _sanitize_error_detail(
                                    json.dumps(chunk["error"]),
                                    secrets=[secret],
                                )
                                raise LLMProviderError(
                                    f"{provider.capitalize()} {model} stream error: {err_detail}",
                                    provider=provider,
                                    status_code=response.status_code,
                                    retryable=False,
                                )

                            for token in parse_chunk(chunk):
                                if token:
                                    emitted = True
                                    if token.strip():
                                        has_non_whitespace = True
                                    yield token

                        if not emitted or not has_non_whitespace:
                            raise LLMProviderError(
                                f"{provider.capitalize()} {model} returned an empty stream.",
                                provider=provider,
                                status_code=response.status_code,
                                retryable=False,
                            )
                        return
            except (httpx.TimeoutException, httpx.TransportError) as err:
                safe_msg = _sanitize_error_detail(str(err), secrets=[secret])
                if not emitted and attempt < self._MAX_ATTEMPTS - 1:
                    delay = _compute_retry_delay(attempt, max_delay=self._MAX_RETRY_DELAY)
                    logger.warning(
                        "[LLMClient] %s (%s) stream error (%s); retrying in %.2fs (attempt %d/%d).",
                        provider,
                        model,
                        safe_msg,
                        delay,
                        attempt + 1,
                        self._MAX_ATTEMPTS,
                    )
                    time.sleep(delay)
                    continue
                raise LLMProviderError(
                    f"{provider.capitalize()} {model} stream request failed: {safe_msg}",
                    provider=provider,
                    status_code=None,
                    retryable=True,
                ) from err
            except (httpx.HTTPError, httpx.StreamError) as err:
                safe_msg = _sanitize_error_detail(str(err), secrets=[secret])
                raise LLMProviderError(
                    f"{provider.capitalize()} {model} stream client error: {safe_msg}",
                    provider=provider,
                    status_code=None,
                    retryable=False,
                ) from err

            if retry_delay is not None:
                time.sleep(retry_delay)
                continue

    def _extract_groq_stream_tokens(
        self,
        chunk: Dict[str, Any],
        *,
        model_name: str,
        temperature: float,
        json_mode: bool,
    ) -> Iterator[str]:
        """Extract trace usage and delta text tokens from a Groq SSE payload."""
        usage = chunk.get("usage") or (chunk.get("x_groq") or {}).get("usage")
        if isinstance(usage, dict):
            attach_llm_trace_metadata(
                provider="groq",
                model=model_name,
                temperature=temperature,
                json_mode=json_mode,
                usage=usage,
            )
        choices = chunk.get("choices") or []
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta") or {}
            if isinstance(delta, dict):
                token = delta.get("content") or ""
                if token:
                    yield token

    def _extract_gemini_stream_tokens(
        self,
        chunk: Dict[str, Any],
        *,
        model_name: str,
        temperature: float,
        json_mode: bool,
    ) -> Iterator[str]:
        """Extract trace usage and text parts from a Gemini SSE payload."""
        usage_meta = chunk.get("usageMetadata")
        if isinstance(usage_meta, dict):
            attach_llm_trace_metadata(
                provider="gemini",
                model=model_name,
                temperature=temperature,
                json_mode=json_mode,
                usage=usage_meta,
            )
        candidates = chunk.get("candidates") or []
        if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
            content = candidates[0].get("content") or {}
            parts = content.get("parts") or [] if isinstance(content, dict) else []
            if isinstance(parts, list):
                for part in parts:
                    if isinstance(part, dict):
                        token = part.get("text") or ""
                        if token:
                            yield token

    def _stream_groq(
        self,
        prompt: str,
        system_prompt: Optional[str],
        json_mode: bool,
        temperature: float,
    ) -> Iterator[str]:
        """Stream content deltas from the Groq OpenAI-compatible endpoint."""
        target_model, headers, payload, api_key = self._build_groq_request(
            prompt, system_prompt, json_mode, temperature, stream=True
        )
        yield from self._stream_sse_with_retries(
            provider="groq",
            model=target_model,
            url=self._GROQ_URL,
            headers=headers,
            payload=payload,
            secret=api_key,
            parse_chunk=lambda chunk: self._extract_groq_stream_tokens(
                chunk,
                model_name=target_model,
                temperature=temperature,
                json_mode=json_mode,
            ),
            allow_404=False,
        )

    def _stream_gemini(
        self,
        prompt: str,
        system_prompt: Optional[str],
        json_mode: bool,
        temperature: float,
    ) -> Iterator[str]:
        """Stream text parts from the Gemini SSE endpoint with HTTP 404 model cascade."""
        models_to_try, headers, payload, api_key = self._build_gemini_request(
            prompt, system_prompt, json_mode, temperature
        )
        last_404_detail = ""
        for model_name in models_to_try:
            url = f"{self._GEMINI_BASE_URL}/{model_name}:streamGenerateContent?alt=sse"
            try:
                yield from self._stream_sse_with_retries(
                    provider="gemini",
                    model=model_name,
                    url=url,
                    headers=headers,
                    payload=payload,
                    secret=api_key,
                    parse_chunk=lambda chunk, m=model_name: self._extract_gemini_stream_tokens(
                        chunk,
                        model_name=m,
                        temperature=temperature,
                        json_mode=json_mode,
                    ),
                    allow_404=True,
                )
                return
            except _ModelNotFoundError as err:
                last_404_detail = str(err)
                continue

        raise LLMProviderError(
            f"All Gemini streaming model attempts failed (HTTP 404): {last_404_detail}",
            provider="gemini",
            status_code=404,
            retryable=False,
        )

    def _call_groq(
        self,
        prompt: str,
        system_prompt: Optional[str],
        json_mode: bool,
        temperature: float,
    ) -> str:
        """Call Groq OpenAI-compatible chat completions REST endpoint."""
        target_model, headers, payload, api_key = self._build_groq_request(
            prompt, system_prompt, json_mode, temperature, stream=False
        )
        data = self._post_json_with_retries(
            provider="groq",
            model=target_model,
            url=self._GROQ_URL,
            headers=headers,
            payload=payload,
            secret=api_key,
            allow_404=False,
        )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LLMProviderError(
                f"Groq {target_model} returned no completion choices.",
                provider="groq",
                status_code=200,
                retryable=False,
            )
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise LLMProviderError(
                f"Groq {target_model} returned empty response content.",
                provider="groq",
                status_code=200,
                retryable=False,
            )

        attach_llm_trace_metadata(
            provider="groq",
            model=target_model,
            temperature=temperature,
            json_mode=json_mode,
            usage=data.get("usage"),
        )
        return content.strip()

    def _call_gemini(
        self,
        prompt: str,
        system_prompt: Optional[str],
        json_mode: bool,
        temperature: float,
    ) -> str:
        """Call Google Gemini REST endpoint with HTTP 404 model fallback cascade."""
        models_to_try, headers, payload, api_key = self._build_gemini_request(
            prompt, system_prompt, json_mode, temperature
        )
        last_404_detail = ""
        for model_name in models_to_try:
            url = f"{self._GEMINI_BASE_URL}/{model_name}:generateContent"
            try:
                data = self._post_json_with_retries(
                    provider="gemini",
                    model=model_name,
                    url=url,
                    headers=headers,
                    payload=payload,
                    secret=api_key,
                    allow_404=True,
                )
            except _ModelNotFoundError as err:
                last_404_detail = str(err)
                continue

            candidates = data.get("candidates")
            if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
                raise LLMProviderError(
                    f"Gemini {model_name} returned no candidates.",
                    provider="gemini",
                    status_code=200,
                    retryable=False,
                )
            content = candidates[0].get("content")
            parts = content.get("parts") if isinstance(content, dict) else None
            if not isinstance(parts, list) or not parts:
                raise LLMProviderError(
                    f"Gemini {model_name} returned no candidate content parts.",
                    provider="gemini",
                    status_code=200,
                    retryable=False,
                )
            text = "".join(
                p.get("text", "")
                for p in parts
                if isinstance(p, dict) and isinstance(p.get("text"), str)
            ).strip()
            if not text:
                raise LLMProviderError(
                    f"Gemini {model_name} returned empty candidate text.",
                    provider="gemini",
                    status_code=200,
                    retryable=False,
                )

            attach_llm_trace_metadata(
                provider="gemini",
                model=model_name,
                temperature=temperature,
                json_mode=json_mode,
                usage=data.get("usageMetadata"),
            )
            return text

        raise LLMProviderError(
            f"All Gemini model attempts failed (HTTP 404): {last_404_detail}",
            provider="gemini",
            status_code=404,
            retryable=False,
        )
