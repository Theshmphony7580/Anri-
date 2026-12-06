"""Offline tests for non-blocking upload, background ingestion queue, and Qdrant thread safety."""

import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Isolate configuration away from live Qdrant Cloud, ./qdrant_data, or LangSmith before importing server.
_TEST_TMP_ROOT = tempfile.TemporaryDirectory(prefix="anri_async_test_")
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

import dashboard.jobs as jobs_mod
import dashboard.server as server_mod
from ingestion.pipeline import IngestionPipeline, IngestionResult
from schemas import DocumentChunk
from storage.vector_store import QdrantVectorStore

_ORIG_SHARED_STORE = server_mod._SHARED_VECTOR_STORE


def tearDownModule() -> None:
    """Close isolated module-level Qdrant handle and remove temp root directory."""
    try:
        _ORIG_SHARED_STORE.close()
    except Exception:
        pass
    _TEST_TMP_ROOT.cleanup()


class _FakeVectorStore:
    """Thread-safe in-memory fake vector store for HTTP endpoint tests."""

    is_remote = False
    collection_name = "test_collection"
    vector_dim = 4

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._hashes: set[str] = set()
        self._points_count = 0

    def add_hash(self, doc_hash: str, chunks: int = 3) -> None:
        with self._lock:
            self._hashes.add(doc_hash)
            self._points_count += chunks

    def has_doc_hash(self, doc_hash: str) -> bool:
        with self._lock:
            return doc_hash in self._hashes

    def get_points_count(self) -> int:
        with self._lock:
            return self._points_count


class _GatePipeline:
    """Controllable fake IngestionPipeline allowing tests to block/inspect worker execution."""

    def __init__(self, fake_store: _FakeVectorStore) -> None:
        self.store = fake_store
        self.started_event = threading.Event()
        self.release_event = threading.Event()
        self.release_event.set()
        self.fail_filenames: set[str] = set()
        self.calls: list[tuple[str, bool]] = []
        self._lock = threading.Lock()
        self.active_count = 0
        self.peak_active_count = 0

    def ingest_file(self, file_path: str, force_reindex: bool = False, progress_callback=None) -> IngestionResult:
        path = Path(file_path)
        with self._lock:
            self.active_count += 1
            self.peak_active_count = max(self.peak_active_count, self.active_count)
            self.calls.append((path.name, force_reindex))

        self.started_event.set()
        try:
            self.release_event.wait(timeout=5.0)
            if progress_callback:
                progress_callback("parsing", f"Parsing {path.name}...")
                progress_callback("embedding", f"Embedding {path.name}...")
                progress_callback("upserting", f"Upserting {path.name}...")

            from ingestion.parser import compute_file_sha256

            doc_hash = compute_file_sha256(file_path)
            if path.name in self.fail_filenames:
                raise RuntimeError(f"Simulated parse failure for {path.name}")

            if not force_reindex and self.store.has_doc_hash(doc_hash):
                return IngestionResult(
                    source_file=file_path,
                    doc_hash=doc_hash,
                    chunk_count=0,
                    status="skipped_duplicate",
                    message="Document already indexed.",
                )

            self.store.add_hash(doc_hash, chunks=4)
            return IngestionResult(
                source_file=file_path,
                doc_hash=doc_hash,
                chunk_count=4,
                status="indexed",
                message=f"Indexed 4 chunks for {path.name}.",
            )
        finally:
            with self._lock:
                self.active_count -= 1


class AsyncUploadIngestionTests(unittest.TestCase):
    """End-to-end API and concurrency tests for async upload & background ingestion."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory(prefix="anri_data_")
        self.data_dir = Path(self.temp_dir.name)
        self.fake_store = _FakeVectorStore()
        self.fake_pipeline = _GatePipeline(self.fake_store)
        self.manager = jobs_mod.IngestionJobManager(
            vector_store=self.fake_store,
            pipeline_factory=lambda: self.fake_pipeline,
            max_workers=1,
            max_history=50,
        )

        self.patches = [
            patch.object(server_mod, "DATA_DIR", self.data_dir),
            patch.object(server_mod, "get_vector_store", return_value=self.fake_store),
            patch.object(server_mod, "_SHARED_VECTOR_STORE", self.fake_store),
            patch.object(server_mod, "get_ingestion_job_manager", return_value=self.manager),
            patch.object(server_mod, "get_embedder", return_value=object()),
            patch.object(server_mod, "get_reranker", return_value=object()),
            patch.object(server_mod, "get_rag_graph", return_value=object()),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self) -> None:
        self.fake_pipeline.release_event.set()
        self.manager.shutdown(timeout=3.0)
        for p in reversed(self.patches):
            p.stop()
        self.temp_dir.cleanup()

    def _wait_until_terminal(self, client: TestClient, job_id: str, timeout: float = 4.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            res = client.get(f"/api/ingest/jobs/{job_id}")
            self.assertEqual(res.status_code, 200)
            body = res.json()
            if body["status"] in {"indexed", "skipped_duplicate", "error"}:
                return body
            time.sleep(0.02)
        self.fail(f"Timed out waiting for job {job_id} to reach terminal status")

    def test_upload_returns_202_before_ingestion_finishes_and_keeps_endpoints_responsive(self) -> None:
        self.fake_pipeline.release_event.clear()

        with TestClient(server_mod.app) as client:
            res = client.post(
                "/api/upload?auto_ingest=true",
                files={"file": ("multi_page.pdf", b"%PDF-1.4 multi page payload", "application/pdf")},
            )
            self.assertEqual(res.status_code, 202)
            payload = res.json()
            self.assertTrue(payload["uploaded"])
            self.assertEqual(payload["filename"], "multi_page.pdf")
            self.assertEqual(payload["ingest_status"], "queued")
            job_id = payload["job_id"]
            self.assertIsNotNone(job_id)

            # Worker starts and blocks on release_event; telemetry & health endpoints must stay responsive.
            self.assertTrue(self.fake_pipeline.started_event.wait(timeout=2.0))
            health_res = client.get("/health")
            self.assertEqual(health_res.status_code, 200)

            stats_res = client.get("/api/stats")
            self.assertEqual(stats_res.status_code, 200)
            self.assertEqual(stats_res.json()["total_documents"], 1)

            docs_res = client.get("/api/documents")
            self.assertEqual(docs_res.status_code, 200)
            docs = docs_res.json()
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0]["ingest_status"], "running")
            self.assertEqual(docs[0]["ingest_job"]["job_id"], job_id)

            # Release ingestion and confirm completion.
            self.fake_pipeline.release_event.set()
            done = self._wait_until_terminal(client, job_id)
            self.assertEqual(done["status"], "indexed")
            self.assertEqual(done["stage"], "completed")
            self.assertEqual(done["chunk_count"], 4)

            docs_after = client.get("/api/documents").json()
            self.assertTrue(docs_after[0]["is_indexed"])
            self.assertEqual(docs_after[0]["ingest_status"], "indexed")

    def test_duplicate_active_upload_reuses_job_and_different_hash_returns_409(self) -> None:
        self.fake_pipeline.release_event.clear()

        with TestClient(server_mod.app) as client:
            first = client.post(
                "/api/upload?auto_ingest=true",
                files={"file": ("report.pdf", b"original-bytes", "application/pdf")},
            )
            self.assertEqual(first.status_code, 202)
            first_job_id = first.json()["job_id"]
            self.assertTrue(self.fake_pipeline.started_event.wait(timeout=2.0))

            # Same filename + same bytes -> deduplicates onto the active job.
            dup = client.post(
                "/api/upload?auto_ingest=true",
                files={"file": ("report.pdf", b"original-bytes", "application/pdf")},
            )
            self.assertEqual(dup.status_code, 202)
            self.assertEqual(dup.json()["job_id"], first_job_id)
            self.assertTrue(dup.json()["deduplicated"])

            # Same filename + different bytes while active -> 409 Conflict, original disk file untouched.
            conflict = client.post(
                "/api/upload?auto_ingest=true",
                files={"file": ("report.pdf", b"replacement-bytes", "application/pdf")},
            )
            self.assertEqual(conflict.status_code, 409)
            self.assertEqual((self.data_dir / "report.pdf").read_bytes(), b"original-bytes")

            self.fake_pipeline.release_event.set()
            self._wait_until_terminal(client, first_job_id)

    def test_multi_file_uploads_are_serialized_and_errors_do_not_stall_worker(self) -> None:
        self.fake_pipeline.fail_filenames.add("broken.pdf")

        with TestClient(server_mod.app) as client:
            res_bad = client.post(
                "/api/upload?auto_ingest=true",
                files={"file": ("broken.pdf", b"bad-pdf", "application/pdf")},
            )
            res_good = client.post(
                "/api/upload?auto_ingest=true",
                files={"file": ("healthy.pdf", b"good-pdf", "application/pdf")},
            )
            self.assertEqual(res_bad.status_code, 202)
            self.assertEqual(res_good.status_code, 202)

            bad_done = self._wait_until_terminal(client, res_bad.json()["job_id"])
            good_done = self._wait_until_terminal(client, res_good.json()["job_id"])

            self.assertEqual(bad_done["status"], "error")
            self.assertIn("Simulated parse failure", bad_done["error"])
            self.assertEqual(good_done["status"], "indexed")
            self.assertEqual(self.fake_pipeline.peak_active_count, 1)

    def test_validation_rejects_empty_and_traversal_filenames(self) -> None:
        with TestClient(server_mod.app) as client:
            empty_res = client.post(
                "/api/upload?auto_ingest=true",
                files={"file": ("empty.pdf", b"", "application/pdf")},
            )
            self.assertEqual(empty_res.status_code, 400)

            trav_res = client.post(
                "/api/upload?auto_ingest=true",
                files={"file": ("../escape.pdf", b"content", "application/pdf")},
            )
            self.assertEqual(trav_res.status_code, 400)

            dot_res = client.post(
                "/api/upload?auto_ingest=true",
                files={"file": (".hidden.pdf", b"content", "application/pdf")},
            )
            self.assertEqual(dot_res.status_code, 400)

    def test_auto_ingest_false_then_manual_ingest_endpoint(self) -> None:
        with TestClient(server_mod.app) as client:
            up = client.post(
                "/api/upload?auto_ingest=false",
                files={"file": ("manual.md", b"# Manual Doc\nHello world", "text/markdown")},
            )
            self.assertEqual(up.status_code, 200)
            self.assertEqual(up.json()["ingest_status"], "unindexed")
            self.assertIsNone(up.json()["job_id"])

            ing = client.post("/api/ingest", json={"filename": "manual.md", "force_reindex": False})
            self.assertEqual(ing.status_code, 202)
            job_id = ing.json()["job_id"]
            done = self._wait_until_terminal(client, job_id)
            self.assertEqual(done["status"], "indexed")

    def test_pipeline_progress_callback_emits_stages(self) -> None:
        stages: list[str] = []

        class _StubParser:
            def parse_document(self, file_path: str):
                return [DocumentChunk(id="c1", text="chunk one", metadata={"doc_hash": "abc", "chunk_id": "c1"})]

        class _StubEmbedder:
            def embed_batch(self, texts):
                return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

        class _StubStore:
            collection_name = "stub"

            def has_doc_hash(self, doc_hash: str) -> bool:
                return False

            def upsert_chunks(self, chunks, vectors) -> None:
                return None

            def delete_by_doc_hash(self, doc_hash: str, exclude_chunk_ids=None) -> None:
                return None

        doc_path = self.data_dir / "sample.txt"
        doc_path.write_text("hello world", encoding="utf-8")

        pipeline = IngestionPipeline(
            vector_store=_StubStore(),
            parser=_StubParser(),
            embedder=_StubEmbedder(),
            vision_captioner=object(),
        )
        res = pipeline.ingest_file(
            str(doc_path),
            progress_callback=lambda stage, _msg: stages.append(stage),
        )
        self.assertEqual(res.status, "indexed")
        self.assertEqual(stages, ["deduplicating", "parsing", "embedding", "upserting"])

    def test_local_qdrant_vector_store_thread_safety(self) -> None:
        with tempfile.TemporaryDirectory(prefix="anri_qdrant_lock_") as qdir:
            store = QdrantVectorStore(path=qdir, collection_name="lock_test")
            errors: list[Exception] = []

            def writer() -> None:
                try:
                    for i in range(5):
                        chunk = DocumentChunk(
                            id=f"doc1_p1_{i:04d}",
                            text=f"Chunk body {i}",
                            metadata={
                                "doc_hash": "hash1",
                                "chunk_id": f"doc1_p1_{i:04d}",
                                "source_file": "doc1.pdf",
                                "page_numbers": [1],
                            },
                        )
                        store.upsert_chunks([chunk], [[0.5, 0.5, 0.5, 0.5]])
                except Exception as exc:
                    errors.append(exc)

            def reader() -> None:
                try:
                    for _ in range(8):
                        store.has_doc_hash("hash1")
                        store.get_points_count()
                        store.search([0.5, 0.5, 0.5, 0.5], top_k=3)
                except Exception as exc:
                    errors.append(exc)

            try:
                t1 = threading.Thread(target=writer)
                t2 = threading.Thread(target=reader)
                t1.start()
                t2.start()
                t1.join(timeout=5.0)
                t2.join(timeout=5.0)
                self.assertEqual(errors, [])
                self.assertTrue(store.has_doc_hash("hash1"))
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
