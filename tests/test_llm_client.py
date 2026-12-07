"""Offline unit tests for fail-loud LLMClient, agent node error propagation, and query routes."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Isolate configuration away from live Qdrant Cloud, ./qdrant_data, or LangSmith before importing server.
_TEST_TMP_ROOT = tempfile.TemporaryDirectory(prefix="anri_llm_test_")
os.environ["QDRANT_PATH"] = str(Path(_TEST_TMP_ROOT.name) / "qdrant_init")
os.environ["QDRANT_URL"] = ""
os.environ["QDRANT_API_KEY"] = ""
os.environ["PARSE_CACHE_DIR"] = str(Path(_TEST_TMP_ROOT.name) / "parse_cache")
os.environ["ENABLE_PARSE_CACHE"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["EMBEDDING_PROVIDER"] = "jina"
os.environ["JINA_EMBEDDING_DIM"] = "4"

from config import get_settings

get_settings.cache_clear()

from fastapi.testclient import TestClient

from agent.graph import build_rag_graph
from agent.llm import LLMClient, LLMConfigurationError, LLMError, LLMProviderError
from agent.nodes import (
    direct_generate_node,
    generate_node,
    grade_node,
    rewrite_node,
    triage_node,
)
from agent.prompts import FALLBACK_REFUSAL_TEMPLATE
import dashboard.server as server_mod
from schemas import DocumentChunk

_ORIG_SHARED_STORE = server_mod._SHARED_VECTOR_STORE


def tearDownModule() -> None:
    """Close isolated module-level Qdrant handle and remove temp root directory."""
    try:
        _ORIG_SHARED_STORE.close()
    except Exception:
        pass
    _TEST_TMP_ROOT.cleanup()


def _parse_sse_events(body_text: str) -> list[dict]:
    """Parse SSE `data: {...}` frames from a streaming response body."""
    events: list[dict] = []
    for block in body_text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    events.append(json.loads(payload))
    return events


class _StubLLM:
    """Minimal stub implementing generate/stream for node tests."""

    def __init__(self, provider: str = "groq", generate_fn=None, stream_fn=None) -> None:
        self.provider = provider
        self._generate_fn = generate_fn
        self._stream_fn = stream_fn

    def generate(self, prompt: str, system_prompt=None, json_mode: bool = False, temperature=None) -> str:
        return self._generate_fn(prompt, system_prompt, json_mode, temperature)

    def stream(self, prompt: str, system_prompt=None, json_mode: bool = False, temperature=None):
        return self._stream_fn(prompt, system_prompt, json_mode, temperature)


class LLMClientTests(unittest.TestCase):
    """Tests covering configuration validation, retries, cascades, streaming, and redaction."""

    def _clear_settings_after(self) -> None:
        get_settings.cache_clear()
        self.addCleanup(get_settings.cache_clear)

    def test_no_mock_fallback_method_exists(self) -> None:
        self.assertFalse(hasattr(LLMClient, "_generate_mock"))

    def test_missing_keys_and_unsupported_provider_raise_configuration_error(self) -> None:
        with patch.dict(
            os.environ,
            {
                "ALLOW_MOCK_FALLBACK": "true",
                "GROQ_API_KEY": "",
                "GEMINI_API_KEY": "",
            },
            clear=False,
        ):
            self._clear_settings_after()

            groq_client = LLMClient(provider="groq", groq_api_key="")
            with self.assertRaises(LLMConfigurationError) as groq_gen_ctx:
                groq_client.generate("hello")
            self.assertIsInstance(groq_gen_ctx.exception, LLMError)
            self.assertIsInstance(groq_gen_ctx.exception, ValueError)
            self.assertEqual(groq_gen_ctx.exception.provider, "groq")

            with self.assertRaises(LLMConfigurationError):
                groq_client.stream("hello")

            gemini_client = LLMClient(provider="gemini", gemini_api_key="   ")
            with self.assertRaises(LLMConfigurationError) as gem_ctx:
                gemini_client.generate("hello")
            self.assertEqual(gem_ctx.exception.provider, "gemini")

            with self.assertRaises(LLMConfigurationError):
                list(gemini_client.stream("hello"))

            bad_provider = LLMClient(provider="anthropic", groq_api_key="gsk_valid")
            with self.assertRaises(LLMConfigurationError) as bad_ctx:
                bad_provider.generate("hello")
            self.assertEqual(bad_ctx.exception.provider, "anthropic")

            with self.assertRaises(LLMConfigurationError):
                bad_provider.stream("hello")

    def test_http_client_ownership_on_close(self) -> None:
        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={"choices": [{"message": {"content": "ok"}}]},
            )
        )
        injected = httpx.Client(transport=transport)
        self.addCleanup(injected.close)

        client_with_injected = LLMClient(
            provider="groq",
            groq_api_key="gsk_test",
            http_client=injected,
        )
        self.assertEqual(client_with_injected.generate("hi"), "ok")
        client_with_injected.close()
        self.assertFalse(injected.is_closed)

        owned_client = LLMClient(provider="groq", groq_api_key="gsk_test")
        pooled = owned_client._get_client()
        self.assertIs(pooled, owned_client._get_client())
        owned_client.close()
        self.assertTrue(pooled.is_closed)

    def test_groq_transient_http_429_and_503_recover_with_capped_retry_after(self) -> None:
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(429, headers={"Retry-After": "60"}, text="rate limited")
            if attempts == 2:
                return httpx.Response(503, text="upstream busy")
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "  Recovered answer  "}}]},
            )

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(http_client.close)
        client = LLMClient(provider="groq", groq_api_key="gsk_test", http_client=http_client)

        with patch("agent.llm.time.sleep") as mock_sleep:
            result = client.generate("hello")

        self.assertEqual(result, "Recovered answer")
        self.assertEqual(attempts, 3)
        self.assertEqual([call.args[0] for call in mock_sleep.call_args_list], [5.0, 2.0])

    def test_groq_transient_transport_errors_recover(self) -> None:
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise httpx.ReadTimeout("timed out", request=request)
            if attempts == 2:
                raise httpx.ConnectError("connection reset", request=request)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "After network recovery"}}]},
            )

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(http_client.close)
        client = LLMClient(provider="groq", groq_api_key="gsk_test", http_client=http_client)

        with patch("agent.llm.time.sleep") as mock_sleep:
            result = client.generate("hello")

        self.assertEqual(result, "After network recovery")
        self.assertEqual(attempts, 3)
        self.assertEqual([call.args[0] for call in mock_sleep.call_args_list], [1.0, 2.0])

    def test_groq_persistent_failures_raise_provider_error_and_redact_secret(self) -> None:
        secret = "gsk_super_secret_token_999"
        calls_401 = 0

        def handler_401(request: httpx.Request) -> httpx.Response:
            nonlocal calls_401
            calls_401 += 1
            return httpx.Response(401, text=f"Invalid Authorization: Bearer {secret}")

        with patch.dict(os.environ, {"ALLOW_MOCK_FALLBACK": "true"}, clear=False):
            self._clear_settings_after()
            http_401 = httpx.Client(transport=httpx.MockTransport(handler_401))
            self.addCleanup(http_401.close)
            client_401 = LLMClient(provider="groq", groq_api_key=secret, http_client=http_401)

            with patch("agent.llm.time.sleep") as mock_sleep:
                with self.assertRaises(LLMProviderError) as ctx_401:
                    client_401.generate("What is ANRI?")
            mock_sleep.assert_not_called()
            self.assertEqual(calls_401, 1)
            self.assertEqual(ctx_401.exception.provider, "groq")
            self.assertEqual(ctx_401.exception.status_code, 401)
            self.assertFalse(ctx_401.exception.retryable)
            self.assertNotIn(secret, str(ctx_401.exception))
            self.assertIn("[REDACTED]", str(ctx_401.exception))

            for status_code in (429, 500):
                attempts = 0

                def handler_fail(request: httpx.Request, code=status_code) -> httpx.Response:
                    nonlocal attempts
                    attempts += 1
                    return httpx.Response(code, text=f"error {code}")

                http_fail = httpx.Client(transport=httpx.MockTransport(handler_fail))
                self.addCleanup(http_fail.close)
                client_fail = LLMClient(provider="groq", groq_api_key=secret, http_client=http_fail)
                with patch("agent.llm.time.sleep"):
                    with self.assertRaises(LLMProviderError) as ctx_fail:
                        client_fail.generate("hello")
                self.assertEqual(attempts, 3)
                self.assertEqual(ctx_fail.exception.status_code, status_code)
                self.assertTrue(ctx_fail.exception.retryable)

            def handler_timeout(request: httpx.Request) -> httpx.Response:
                raise httpx.ReadTimeout("read timed out", request=request)

            http_timeout = httpx.Client(transport=httpx.MockTransport(handler_timeout))
            self.addCleanup(http_timeout.close)
            client_timeout = LLMClient(provider="groq", groq_api_key=secret, http_client=http_timeout)
            with patch("agent.llm.time.sleep"):
                with self.assertRaises(LLMProviderError) as ctx_timeout:
                    client_timeout.generate("hello")
            self.assertIsNone(ctx_timeout.exception.status_code)
            self.assertTrue(ctx_timeout.exception.retryable)

    def test_malformed_json_and_empty_content_raise_provider_error(self) -> None:
        bad_json_client = httpx.Client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text="not-json"))
        )
        self.addCleanup(bad_json_client.close)
        client_bad_json = LLMClient(provider="groq", groq_api_key="gsk_test", http_client=bad_json_client)
        with self.assertRaises(LLMProviderError) as ctx_json:
            client_bad_json.generate("hello")
        self.assertFalse(ctx_json.exception.retryable)

        empty_client = httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json={"choices": [{"message": {"content": "   "}}]})
            )
        )
        self.addCleanup(empty_client.close)
        client_empty = LLMClient(provider="groq", groq_api_key="gsk_test", http_client=empty_client)
        with self.assertRaises(LLMProviderError) as ctx_empty:
            client_empty.generate("hello")
        self.assertFalse(ctx_empty.exception.retryable)

    def test_gemini_404_cascade_without_masking_non_404_errors(self) -> None:
        requested_urls: list[str] = []

        def cascade_handler(request: httpx.Request) -> httpx.Response:
            requested_urls.append(str(request.url))
            if "gemini-3.6-flash" in str(request.url):
                return httpx.Response(404, text="model not found")
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "Gemini fallback ok"}]}}]},
            )

        http_cascade = httpx.Client(transport=httpx.MockTransport(cascade_handler))
        self.addCleanup(http_cascade.close)
        client = LLMClient(
            provider="gemini",
            gemini_api_key="gem_secret_123",
            gemini_model="gemini-3.6-flash",
            http_client=http_cascade,
        )
        self.assertEqual(client.generate("hello"), "Gemini fallback ok")
        self.assertEqual(len(requested_urls), 2)
        self.assertIn("gemini-3.6-flash:generateContent", requested_urls[0])
        self.assertIn("gemini-flash-latest:generateContent", requested_urls[1])

        auth_urls: list[str] = []

        def auth_fail_handler(request: httpx.Request) -> httpx.Response:
            auth_urls.append(str(request.url))
            return httpx.Response(401, text="bad key gem_secret_123")

        http_auth = httpx.Client(transport=httpx.MockTransport(auth_fail_handler))
        self.addCleanup(http_auth.close)
        client_auth = LLMClient(
            provider="gemini",
            gemini_api_key="gem_secret_123",
            gemini_model="gemini-3.6-flash",
            http_client=http_auth,
        )
        with self.assertRaises(LLMProviderError) as ctx_auth:
            client_auth.generate("hello")
        self.assertEqual(len(auth_urls), 1)
        self.assertEqual(ctx_auth.exception.status_code, 401)
        self.assertNotIn("gem_secret_123", str(ctx_auth.exception))

        all_404_client = httpx.Client(
            transport=httpx.MockTransport(lambda req: httpx.Response(404, text="missing"))
        )
        self.addCleanup(all_404_client.close)
        client_all_404 = LLMClient(
            provider="gemini",
            gemini_api_key="gem_secret_123",
            gemini_model="gemini-3.6-flash",
            http_client=all_404_client,
        )
        with self.assertRaises(LLMProviderError) as ctx_404:
            client_all_404.generate("hello")
        self.assertEqual(ctx_404.exception.status_code, 404)

        retry_urls: list[str] = []

        def persistent_429_handler(request: httpx.Request) -> httpx.Response:
            retry_urls.append(str(request.url))
            return httpx.Response(429, headers={"Retry-After": "0"}, text="quota exceeded")

        http_429 = httpx.Client(transport=httpx.MockTransport(persistent_429_handler))
        self.addCleanup(http_429.close)
        client_429 = LLMClient(
            provider="gemini",
            gemini_api_key="gem_secret_123",
            gemini_model="gemini-3.6-flash",
            http_client=http_429,
        )
        with patch("agent.llm.time.sleep"):
            with self.assertRaises(LLMProviderError) as ctx_gem_429:
                client_429.generate("hello")
        self.assertEqual(ctx_gem_429.exception.status_code, 429)
        self.assertEqual(len(retry_urls), 3)
        self.assertTrue(all("gemini-3.6-flash:generateContent" in u for u in retry_urls))

        stream_urls: list[str] = []

        def stream_cascade_handler(request: httpx.Request) -> httpx.Response:
            stream_urls.append(str(request.url))
            if "gemini-3.6-flash" in str(request.url):
                return httpx.Response(404, text="not found")
            sse = 'data: {"candidates": [{"content": {"parts": [{"text": "Gem stream"}]}}]}\n\n'
            return httpx.Response(200, content=sse.encode("utf-8"))

        http_stream_cascade = httpx.Client(transport=httpx.MockTransport(stream_cascade_handler))
        self.addCleanup(http_stream_cascade.close)
        client_stream_cascade = LLMClient(
            provider="gemini",
            gemini_api_key="gem_secret_123",
            gemini_model="gemini-3.6-flash",
            http_client=http_stream_cascade,
        )
        self.assertEqual(list(client_stream_cascade.stream("hello")), ["Gem stream"])
        self.assertEqual(len(stream_urls), 2)
        self.assertIn("gemini-3.6-flash:streamGenerateContent", stream_urls[0])
        self.assertIn("gemini-flash-latest:streamGenerateContent", stream_urls[1])

    def test_streaming_retries_pre_token_and_fails_immediately_mid_stream(self) -> None:
        pre_token_attempts = 0

        def pre_token_handler(request: httpx.Request) -> httpx.Response:
            nonlocal pre_token_attempts
            pre_token_attempts += 1
            if pre_token_attempts == 1:
                return httpx.Response(429, headers={"Retry-After": "0"}, text="rate limit")
            sse_body = (
                'data: {"choices": [{"delta": {"content": "Hello "}}]}\n\n'
                'data: {"choices": [{"delta": {"content": "ANRI"}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse_body.encode("utf-8"))

        http_recover = httpx.Client(transport=httpx.MockTransport(pre_token_handler))
        self.addCleanup(http_recover.close)
        client_recover = LLMClient(provider="groq", groq_api_key="gsk_test", http_client=http_recover)
        with patch("agent.llm.time.sleep"):
            tokens = list(client_recover.stream("hello"))
        self.assertEqual(tokens, ["Hello ", "ANRI"])
        self.assertEqual(pre_token_attempts, 2)

        mid_stream_requests = 0

        def mid_stream_handler(request: httpx.Request) -> httpx.Response:
            nonlocal mid_stream_requests
            mid_stream_requests += 1

            def byte_chunks():
                yield b'data: {"choices": [{"delta": {"content": "Partial "}}]}\n\n'
                raise httpx.ReadTimeout("stream dropped mid-response", request=request)

            return httpx.Response(200, content=byte_chunks())

        with patch.dict(os.environ, {"ALLOW_MOCK_FALLBACK": "true"}, clear=False):
            self._clear_settings_after()
            http_mid = httpx.Client(transport=httpx.MockTransport(mid_stream_handler))
            self.addCleanup(http_mid.close)
            client_mid = LLMClient(provider="groq", groq_api_key="gsk_test", http_client=http_mid)

            received: list[str] = []
            with patch("agent.llm.time.sleep") as mock_sleep:
                with self.assertRaises(LLMProviderError) as mid_ctx:
                    for tok in client_mid.stream("hello"):
                        received.append(tok)

        self.assertEqual(received, ["Partial "])
        self.assertEqual(mid_stream_requests, 1)
        mock_sleep.assert_not_called()
        self.assertEqual(mid_ctx.exception.provider, "groq")

        gemini_stream_urls: list[str] = []

        def gemini_mid_handler(request: httpx.Request) -> httpx.Response:
            gemini_stream_urls.append(str(request.url))

            def byte_chunks():
                yield b'data: {"candidates": [{"content": {"parts": [{"text": "Start"}]}}]}\n\n'
                raise httpx.RemoteProtocolError("upstream reset", request=request)

            return httpx.Response(200, content=byte_chunks())

        http_gem_mid = httpx.Client(transport=httpx.MockTransport(gemini_mid_handler))
        self.addCleanup(http_gem_mid.close)
        client_gem_mid = LLMClient(
            provider="gemini",
            gemini_api_key="gem_test",
            gemini_model="gemini-3.6-flash",
            http_client=http_gem_mid,
        )
        gem_received: list[str] = []
        with patch("agent.llm.time.sleep") as gem_sleep:
            with self.assertRaises(LLMProviderError):
                for tok in client_gem_mid.stream("hello"):
                    gem_received.append(tok)
        self.assertEqual(gem_received, ["Start"])
        self.assertEqual(len(gemini_stream_urls), 1)
        gem_sleep.assert_not_called()


class AgentNodeErrorPropagationTests(unittest.TestCase):
    """Tests ensuring LangGraph nodes fail fast on LLMError and preserve valid fallbacks."""

    def test_triage_node_reraises_llm_error_without_invoking_retrieval(self) -> None:
        failing_llm = _StubLLM(
            provider="groq",
            generate_fn=lambda *args, **kwargs: (_ for _ in ()).throw(
                LLMProviderError("Groq 503", provider="groq", status_code=503, retryable=True)
            ),
        )
        with self.assertRaises(LLMProviderError):
            triage_node({"question": "What is ANRI?"}, llm=failing_llm)

        graph = build_rag_graph()
        with (
            patch("agent.nodes.LLMClient", return_value=failing_llm),
            patch("agent.nodes.get_embedder") as mock_get_embedder,
            patch("agent.nodes.get_vector_store") as mock_get_vs,
        ):
            with self.assertRaises(LLMProviderError):
                graph.invoke(
                    {
                        "question": "What is ANRI?",
                        "chat_history": [],
                        "retrieved_chunks": [],
                        "confidence_score": 0.0,
                        "rewritten_question": None,
                        "intent": None,
                        "answer": "",
                        "retry_count": 0,
                    }
                )
        mock_get_embedder.assert_not_called()
        mock_get_vs.assert_not_called()

    def test_triage_node_defaults_to_retrieval_on_malformed_json(self) -> None:
        non_json_llm = _StubLLM(
            provider="groq",
            generate_fn=lambda *args, **kwargs: "definitely not json",
        )
        result = triage_node({"question": "Explain Qdrant"}, llm=non_json_llm)
        self.assertEqual(result, {"intent": "retrieval"})

    def test_grade_node_guards_non_numeric_confidence_and_propagates_llm_error(self) -> None:
        chunk = DocumentChunk(id="c1", text="Sample context", metadata={"source_file": "doc.md"})
        bad_conf_llm = _StubLLM(
            provider="groq",
            generate_fn=lambda *args, **kwargs: '{"is_relevant": true, "confidence": "high"}',
        )
        graded = grade_node({"question": "Q", "retrieved_chunks": [chunk]}, llm=bad_conf_llm)
        self.assertEqual(graded["confidence_score"], 0.0)

        err_llm = _StubLLM(
            provider="groq",
            generate_fn=lambda *args, **kwargs: (_ for _ in ()).throw(
                LLMConfigurationError("missing key", provider="groq")
            ),
        )
        with self.assertRaises(LLMConfigurationError):
            grade_node({"question": "Q", "retrieved_chunks": [chunk]}, llm=err_llm)

    def test_rewrite_node_falls_back_to_original_question_when_empty(self) -> None:
        empty_rewrite_llm = _StubLLM(
            provider="groq",
            generate_fn=lambda *args, **kwargs: '  "" \n ',
        )
        res = rewrite_node({"question": "original technical query", "retry_count": 0}, llm=empty_rewrite_llm)
        self.assertEqual(res["rewritten_question"], "original technical query")
        self.assertEqual(res["retry_count"], 1)

    def test_generate_nodes_reject_empty_output_and_keep_refusal_branch(self) -> None:
        empty_llm = _StubLLM(
            provider="groq",
            generate_fn=lambda *args, **kwargs: "   ",
            stream_fn=lambda *args, **kwargs: iter(["  ", "\n"]),
        )
        chunk = DocumentChunk(id="c1", text="Doc text", metadata={"source_file": "doc.md"})

        with self.assertRaises(LLMProviderError):
            generate_node(
                {
                    "question": "What is X?",
                    "retrieved_chunks": [chunk],
                    "confidence_score": 0.9,
                    "retry_count": 0,
                    "stream_answer": False,
                },
                llm=empty_llm,
            )

        with patch("agent.nodes.get_stream_writer", return_value=lambda _: None):
            with self.assertRaises(LLMProviderError):
                direct_generate_node(
                    {"question": "hi", "stream_answer": True},
                    llm=empty_llm,
                )

        # Refusal branch should bypass LLM generation cleanly
        refusal_out = generate_node(
            {
                "question": "Unknown?",
                "retrieved_chunks": [chunk],
                "confidence_score": 0.2,
                "retry_count": 2,
                "stream_answer": False,
            },
            llm=empty_llm,
        )
        expected_prefix = FALLBACK_REFUSAL_TEMPLATE.format(
            confidence_score=0.2,
            threshold=get_settings().CONFIDENCE_THRESHOLD,
        )[:30]
        self.assertTrue(refusal_out["answer"].startswith(expected_prefix))


class ServerQueryErrorMappingTests(unittest.TestCase):
    """Tests for /api/query HTTP mapping and /api/query/stream structured SSE error events."""

    def test_blank_question_rejected_with_400(self) -> None:
        with TestClient(server_mod.app) as client:
            resp_sync = client.post("/api/query", json={"question": "   "})
            self.assertEqual(resp_sync.status_code, 400)
            self.assertIn("Question must not be empty", resp_sync.json()["detail"])

            resp_stream = client.post("/api/query/stream", json={"question": ""})
            self.assertEqual(resp_stream.status_code, 400)

    def test_api_query_maps_llm_errors_to_http_statuses(self) -> None:
        cases = [
            (LLMConfigurationError("Missing GROQ_API_KEY", provider="groq"), 503),
            (LLMProviderError("Rate limited", provider="groq", status_code=429, retryable=True), 429),
            (LLMProviderError("Bad gateway", provider="gemini", status_code=500, retryable=True), 502),
            (LLMProviderError("Timeout", provider="groq", status_code=None, retryable=True), 502),
        ]

        with TestClient(server_mod.app) as client:
            for exc, expected_status in cases:
                with patch.object(server_mod, "_collect_query_trace", side_effect=exc):
                    res = client.post("/api/query", json={"question": "What is ANRI?"})
                self.assertEqual(res.status_code, expected_status)
                self.assertEqual(res.json()["detail"], str(exc))

            with patch.object(server_mod, "_collect_query_trace", side_effect=RuntimeError("boom")):
                res_500 = client.post("/api/query", json={"question": "What is ANRI?"})
            self.assertEqual(res_500.status_code, 500)
            self.assertEqual(res_500.json()["detail"], "Unexpected error during query execution.")

    def test_api_query_stream_emits_structured_sse_error_pre_and_mid_stream(self) -> None:
        class _PreStreamErrorGraph:
            def stream(self, *args, **kwargs):
                raise LLMConfigurationError("Missing API key", provider="gemini")

        class _MidStreamErrorGraph:
            def stream(self, *args, **kwargs):
                yield ("custom", {"type": "answer_token", "token": "Hello "})
                raise LLMProviderError(
                    "Stream dropped",
                    provider="groq",
                    status_code=502,
                    retryable=True,
                )

        class _UnexpectedErrorGraph:
            def stream(self, *args, **kwargs):
                raise ValueError("unexpected bug")

        with TestClient(server_mod.app) as client:
            with patch.object(server_mod, "get_rag_graph", return_value=_PreStreamErrorGraph()):
                res_pre = client.post("/api/query/stream", json={"question": "Explain ANRI"})
            self.assertEqual(res_pre.status_code, 200)
            pre_events = _parse_sse_events(res_pre.text)
            self.assertEqual(len(pre_events), 1)
            self.assertEqual(
                pre_events[0],
                {
                    "event": "error",
                    "detail": "Missing API key",
                    "error_type": "LLMConfigurationError",
                    "provider": "gemini",
                    "status_code": None,
                    "partial": False,
                },
            )

            with patch.object(server_mod, "get_rag_graph", return_value=_MidStreamErrorGraph()):
                res_mid = client.post("/api/query/stream", json={"question": "Explain ANRI"})
            self.assertEqual(res_mid.status_code, 200)
            mid_events = _parse_sse_events(res_mid.text)
            self.assertEqual(len(mid_events), 2)
            self.assertEqual(mid_events[0], {"event": "token", "token": "Hello "})
            self.assertEqual(
                mid_events[1],
                {
                    "event": "error",
                    "detail": "Stream dropped",
                    "error_type": "LLMProviderError",
                    "provider": "groq",
                    "status_code": 502,
                    "partial": True,
                },
            )

            with patch.object(server_mod, "get_rag_graph", return_value=_UnexpectedErrorGraph()):
                res_unexpected = client.post("/api/query/stream", json={"question": "Explain ANRI"})
            self.assertEqual(res_unexpected.status_code, 200)
            unexp_events = _parse_sse_events(res_unexpected.text)
            self.assertEqual(
                unexp_events,
                [
                    {
                        "event": "error",
                        "detail": "Unexpected error during query execution.",
                        "partial": False,
                    }
                ],
            )

    def test_api_query_stream_records_first_token_latency_and_none_without_tokens(self) -> None:
        class _StreamingGraph:
            def stream(self, *args, **kwargs):
                yield ("updates", {"triage": {"intent": "direct"}})
                yield ("custom", {"type": "answer_token", "token": "   \n"})
                yield ("custom", {"type": "answer_token", "token": "Hello"})
                yield ("custom", {"type": "answer_token", "token": " world"})
                yield (
                    "updates",
                    {"direct_generate": {"answer": "Hello world", "confidence_score": 1.0, "retrieved_chunks": []}},
                )

        class _NoTokenGraph:
            def stream(self, *args, **kwargs):
                yield ("updates", {"triage": {"intent": "retrieval"}})
                yield ("updates", {"generate": {"answer": "Refusal message"}})

        with TestClient(server_mod.app) as client:
            with patch.object(server_mod, "get_rag_graph", return_value=_StreamingGraph()):
                res_stream = client.post("/api/query/stream", json={"question": "Hi"})
            self.assertEqual(res_stream.status_code, 200)
            stream_events = _parse_sse_events(res_stream.text)
            self.assertEqual(
                [ev for ev in stream_events if ev["event"] == "token"],
                [
                    {"event": "token", "token": "   \n"},
                    {"event": "token", "token": "Hello"},
                    {"event": "token", "token": " world"},
                ],
            )
            complete_ev = next(ev for ev in stream_events if ev["event"] == "complete")
            trace = complete_ev["trace"]
            self.assertIsNotNone(trace["first_token_latency_ms"])
            self.assertGreaterEqual(trace["first_token_latency_ms"], 0.0)
            self.assertLessEqual(trace["first_token_latency_ms"], trace["total_latency_ms"])

            with patch.object(server_mod, "get_rag_graph", return_value=_NoTokenGraph()):
                res_no_tokens = client.post("/api/query/stream", json={"question": "Unknown"})
                res_sync = client.post("/api/query", json={"question": "Unknown"})
            self.assertEqual(res_no_tokens.status_code, 200)
            no_tok_events = _parse_sse_events(res_no_tokens.text)
            self.assertIsNone(no_tok_events[-1]["trace"]["first_token_latency_ms"])
            self.assertEqual(res_sync.status_code, 200)
            self.assertIsNone(res_sync.json()["first_token_latency_ms"])


if __name__ == "__main__":
    unittest.main()
