"""Vision & Per-Page OCR client supporting Jina AI (`jina-ocr-v1` / `jina-vlm`) and Gemini Vision."""

import base64
import logging
import threading
import time
from typing import Optional

import httpx

from config import get_settings

logger = logging.getLogger(__name__)

# Finalized Forensic Document Intelligence prompt for diagram/figure captioning
DEFAULT_CHART_PROMPT = """Role: You are a Forensic Document Intelligence Engine parsing visual figures for an enterprise RAG knowledge base.
Objective: Extract all visible semantic, architectural, and quantitative information with forensic accuracy.

### Execution Format:

1. VISUAL IDENTITY & TITLE:
   - Primary Title: [Transcribe verbatim, including any subtitles or figure numbers]
   - Media Classification: [e.g., System Architecture, Sequence Flow, Bar Graph, Line Chart, Entity-Relationship, Network Topology]

2. LABELED ENTITY INVENTORY:
   - Named Nodes / Components: [Alphabetical list of all labeled boxes, servers, services, database tables, or technologies]
   - Categorical Legends & Keys: [Exact text of all legend labels, color-coded keys, and footnotes]

3. DATA VALUES & QUANTITATIVE FINDINGS (If chart / plot):
   - Axes & Units: [X-axis label, Y-axis label, scale intervals, and measurement units]
   - Discrete Metrics: [Transcribe key data points, high/low extremes, anomalies, and exact percentage changes]

4. STRUCTURAL FLOW & TOPOLOGY (If diagram / flowchart):
   - Directional Chains: [Map flows strictly in format: Source -> Action/Protocol -> Target]
   - Cluster Groupings: [List elements contained inside boundary boxes, VPCs, subnets, or conceptual zones]

5. FORENSIC SYNTHESIS:
   - Primary Takeaway: [Max 25 words: the core technical fact or business metric demonstrated]

### Negative Constraints (Strict):
- Never output conversational preamble, disclaimers, or introductory sentences.
- Never guess or extrapolate: if a label or number is partially cropped or illegible, write "[illegible]".
- Never comment on visual aesthetics, colors, or diagram quality.
- Output raw structured markdown only."""

DEFAULT_PAGE_OCR_PROMPT = (
    "Transcribe all visible text, headings, code blocks, and tables on this document page "
    "into clean Markdown. Preserve structure, exact identifiers, numbers, and table cells verbatim. "
    "Do not add commentary or invent missing text."
)


class VLMVisionCaptioner:
    """Generates page OCR transcriptions and visual figure summaries via Jina AI or Gemini Vision."""

    _RETRYABLE_STATUS = {429, 500, 502, 503, 504}

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
    ):
        settings = get_settings()
        self.provider = (provider or getattr(settings, "VISION_PROVIDER", "jina")).lower()
        self.jina_api_key = (api_key if (self.provider == "jina" and api_key) else settings.JINA_API_KEY) or ""
        self.jina_base_url = settings.JINA_API_BASE_URL.rstrip("/")
        self.jina_ocr_model = model or getattr(settings, "JINA_OCR_MODEL", "jina-ocr-v1")
        self.jina_vlm_model = getattr(settings, "JINA_VLM_MODEL", "jina-vlm")
        self.gemini_api_key = (api_key if (self.provider == "gemini" and api_key) else settings.GEMINI_API_KEY) or ""
        self.gemini_model = model or settings.GEMINI_MODEL
        self.gemini_base_url = "https://generativelanguage.googleapis.com/v1beta"
        self.timeout = getattr(settings, "JINA_TIMEOUT_SECONDS", 45.0)
        self.prompt = DEFAULT_CHART_PROMPT
        self._client_lock = threading.RLock()
        self._client: Optional[httpx.Client] = None

    def _get_client(self) -> httpx.Client:
        """Return a pooled httpx client reused across OCR/VLM requests."""
        with self._client_lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.Client(timeout=self.timeout)
            return self._client

    def ocr_page(
        self,
        image_bytes: bytes,
        mime_type: str = "image/png",
        prompt: Optional[str] = None,
    ) -> str:
        """Transcribe a single document page image into Markdown using `jina-ocr-v1` (or Gemini fallback)."""
        effective_prompt = prompt if prompt is not None else DEFAULT_PAGE_OCR_PROMPT
        if self.provider == "jina":
            return self._call_jina_vision(
                image_bytes=image_bytes,
                mime_type=mime_type,
                prompt=effective_prompt,
                model_name=self.jina_ocr_model,
                max_tokens=4096,
            )
        return self._call_gemini_vision(
            image_bytes=image_bytes,
            mime_type=mime_type,
            prompt=effective_prompt,
            max_tokens=4096,
        )

    def describe_figure(
        self,
        image_bytes: bytes,
        mime_type: str = "image/png",
        prompt: Optional[str] = None,
    ) -> str:
        """Generate a forensic textual summary for a cropped figure or standalone image."""
        effective_prompt = prompt if prompt is not None else self.prompt
        if self.provider == "jina":
            try:
                return self._call_jina_vision(
                    image_bytes=image_bytes,
                    mime_type=mime_type,
                    prompt=effective_prompt,
                    model_name=self.jina_vlm_model,
                    max_tokens=1024,
                )
            except Exception as vlm_err:
                if self.jina_vlm_model != self.jina_ocr_model:
                    logger.warning(f"[VLMVisionCaptioner] {self.jina_vlm_model} failed ({vlm_err}); retrying with {self.jina_ocr_model}.")
                    return self._call_jina_vision(
                        image_bytes=image_bytes,
                        mime_type=mime_type,
                        prompt=effective_prompt,
                        model_name=self.jina_ocr_model,
                        max_tokens=1024,
                    )
                raise

        return self._call_gemini_vision(
            image_bytes=image_bytes,
            mime_type=mime_type,
            prompt=effective_prompt,
            max_tokens=1024,
        )

    def _call_jina_vision(
        self,
        image_bytes: bytes,
        mime_type: str,
        prompt: str,
        model_name: str,
        max_tokens: int,
    ) -> str:
        """Invoke Jina `/v1/chat/completions` with a base64 image payload."""
        settings = get_settings()
        api_key = self.jina_api_key.strip()
        if not api_key:
            if settings.ALLOW_MOCK_FALLBACK:
                return self._offline_mock_summary()
            raise ValueError(
                "[VLMVisionCaptioner] JINA_API_KEY is not configured and ALLOW_MOCK_FALLBACK=False."
            )

        b64_image = base64.b64encode(image_bytes).decode("utf-8")
        url = f"{self.jina_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_image}"}},
                    ],
                }
            ],
            "temperature": 0.1,
            "max_completion_tokens": max_tokens,
        }

        client = self._get_client()
        for attempt in range(3):
            try:
                response = client.post(url, headers=headers, json=payload)
                if response.status_code in self._RETRYABLE_STATUS and attempt < 2:
                    retry_after = float(response.headers.get("retry-after", 2.0 * (attempt + 1)))
                    time.sleep(min(retry_after, 10.0))
                    continue
                response.raise_for_status()
                data = response.json()
                choices = data.get("choices", [])
                if choices:
                    text = (choices[0].get("message", {}).get("content") or "").strip()
                    if text:
                        return text
                raise RuntimeError(f"Jina vision model '{model_name}' returned empty content.")
            except (httpx.TimeoutException, httpx.TransportError) as err:
                if attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                if settings.ALLOW_MOCK_FALLBACK:
                    return self._offline_mock_summary()
                raise RuntimeError(f"[VLMVisionCaptioner] Jina request failed: {err}") from err
            except Exception as err:
                if settings.ALLOW_MOCK_FALLBACK:
                    return self._offline_mock_summary()
                raise RuntimeError(f"[VLMVisionCaptioner] Jina vision failed ({model_name}): {err}") from err

        raise RuntimeError(f"[VLMVisionCaptioner] Jina vision failed ({model_name}) after retries.")

    def _call_gemini_vision(
        self,
        image_bytes: bytes,
        mime_type: str,
        prompt: str,
        max_tokens: int,
    ) -> str:
        """Invoke Gemini Vision API with secure headers and mock-fallback discipline."""
        settings = get_settings()
        api_key = self.gemini_api_key.strip()
        if not api_key:
            if settings.ALLOW_MOCK_FALLBACK:
                return self._offline_mock_summary()
            raise ValueError(
                "[VLMVisionCaptioner] GEMINI_API_KEY is not configured and ALLOW_MOCK_FALLBACK=False."
            )

        b64_image = base64.b64encode(image_bytes).decode("utf-8")
        url = f"{self.gemini_base_url}/models/{self.gemini_model}:generateContent"
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": mime_type, "data": b64_image}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": max_tokens,
            },
        }

        try:
            client = self._get_client()
            response = client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts:
                    text = parts[0].get("text", "").strip()
                    if text:
                        return text
            raise RuntimeError("Gemini Vision API returned empty content.")
        except Exception as e:
            if settings.ALLOW_MOCK_FALLBACK:
                return self._offline_mock_summary()
            raise RuntimeError(f"[VLMVisionCaptioner] Gemini vision failed: {e}") from e

    @staticmethod
    def _offline_mock_summary() -> str:
        """Deterministic figure summary used only when ALLOW_MOCK_FALLBACK=True."""
        return (
            "### 1. VISUAL IDENTITY & TITLE\n"
            "- Primary Title: [Offline Mock Figure]\n"
            "- Media Classification: Diagram\n\n"
            "### 2. LABELED ENTITY INVENTORY\n"
            "- Named Nodes: [Component A, Component B]\n\n"
            "### 5. FORENSIC SYNTHESIS\n"
            "- Primary Takeaway: Offline test figure indexed with ALLOW_MOCK_FALLBACK=True."
        )
