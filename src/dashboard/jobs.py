"""Bounded background ingestion job queue and status registry for ANRI."""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
import queue
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

from ingestion.pipeline import IngestionPipeline
from storage.vector_store import QdrantVectorStore, get_vector_store

logger = logging.getLogger(__name__)

ACTIVE_JOB_STATUSES = frozenset({"queued", "running"})
TERMINAL_JOB_STATUSES = frozenset({"indexed", "skipped_duplicate", "error"})


def _utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601."""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class IngestionJob:
    """Mutable state record for a single asynchronous document ingestion job."""

    job_id: str
    filename: str
    file_path: str
    resolved_path: str
    doc_hash: str
    force_reindex: bool = False
    status: str = "queued"
    stage: str = "queued"
    chunk_count: Optional[int] = None
    message: str = "Queued for background ingestion."
    error: Optional[str] = None
    created_at: str = field(default_factory=_utc_now_iso)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    done_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize job telemetry for REST API responses."""
        return {
            "job_id": self.job_id,
            "filename": self.filename,
            "source_file": self.file_path,
            "doc_hash": self.doc_hash,
            "force_reindex": self.force_reindex,
            "status": self.status,
            "stage": self.stage,
            "chunk_count": self.chunk_count,
            "message": self.message,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class IngestionJobManager:
    """Thread-safe bounded single-worker queue executing IngestionPipeline off the request path."""

    def __init__(
        self,
        vector_store: Optional[QdrantVectorStore] = None,
        pipeline_factory: Optional[Callable[[], IngestionPipeline]] = None,
        max_workers: int = 1,
        max_history: int = 200,
    ):
        self._vector_store = vector_store
        self._pipeline_factory = pipeline_factory
        self._max_workers = max(1, int(max_workers))
        self._max_history = max(10, int(max_history))

        self._lock = threading.RLock()
        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._jobs: Dict[str, IngestionJob] = {}
        self._job_order: deque[str] = deque()
        self._workers: List[threading.Thread] = []
        self._stop_event = threading.Event()
        self._started = False
        self._shared_pipeline: Optional[IngestionPipeline] = None

    def _get_pipeline(self) -> IngestionPipeline:
        """Lazily create or invoke the configured IngestionPipeline instance."""
        if self._pipeline_factory is not None:
            return self._pipeline_factory()
        with self._lock:
            if self._shared_pipeline is None:
                store = self._vector_store or get_vector_store()
                self._shared_pipeline = IngestionPipeline(vector_store=store)
            return self._shared_pipeline

    def start(self) -> None:
        """Ensure background ingestion worker thread(s) are running."""
        with self._lock:
            self._workers = [w for w in self._workers if w.is_alive()]
            if self._started and len(self._workers) >= self._max_workers:
                return

            self._stop_event.clear()
            # Drain any leftover shutdown sentinels while preserving unstarted job IDs.
            kept_items: List[str] = []
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is not None:
                    kept_items.append(item)
            for item in kept_items:
                self._queue.put(item)

            for idx in range(len(self._workers), self._max_workers):
                worker = threading.Thread(
                    target=self._worker_loop,
                    name=f"anri-ingest-worker-{idx}",
                    daemon=True,
                )
                worker.start()
                self._workers.append(worker)
            self._started = True

    def shutdown(self, timeout: float = 5.0) -> None:
        """Stop accepting new work and wait briefly for active workers to exit."""
        with self._lock:
            if not self._started and not self._workers:
                return
            self._stop_event.set()
            workers = [w for w in self._workers if w.is_alive()]

            # Cancel unstarted queued jobs so wait_for_job callers never hang on shutdown.
            pending_ids: List[str] = []
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is not None:
                    pending_ids.append(item)

            for job_id in pending_ids:
                job = self._jobs.get(job_id)
                if job and job.status == "queued":
                    job.status = "error"
                    job.stage = "failed"
                    job.chunk_count = 0
                    job.error = "Ingestion cancelled because server is shutting down."
                    job.message = job.error
                    job.finished_at = _utc_now_iso()
                    job.done_event.set()

            for _ in workers:
                self._queue.put(None)

        deadline = timeout / max(1, len(workers))
        for worker in workers:
            worker.join(timeout=deadline)

        with self._lock:
            self._workers = [w for w in self._workers if w.is_alive()]
            self._started = bool(self._workers)
            if not self._workers:
                self._shared_pipeline = None

    def has_active_job_for_path(self, file_path: str) -> Optional[Dict[str, Any]]:
        """Return an active queued/running job targeting the same resolved path, if any."""
        resolved = str(Path(file_path).resolve())
        with self._lock:
            for job_id in reversed(self._job_order):
                job = self._jobs.get(job_id)
                if job and job.resolved_path == resolved and job.status in ACTIVE_JOB_STATUSES:
                    return job.to_dict()
            return None

    def enqueue(
        self,
        file_path: str,
        doc_hash: str,
        force_reindex: bool = False,
    ) -> Tuple[Dict[str, Any], bool]:
        """Queue a file for background ingestion, deduplicating active identical jobs.

        Returns `(job_dict, created)` where `created` is `False` if an equivalent active
        job was reused.
        """
        path_obj = Path(file_path)
        resolved = str(path_obj.resolve())

        with self._lock:
            self.start()

            for job_id in reversed(self._job_order):
                existing = self._jobs.get(job_id)
                if (
                    existing
                    and existing.status in ACTIVE_JOB_STATUSES
                    and existing.resolved_path == resolved
                    and existing.doc_hash == doc_hash
                ):
                    if not force_reindex or existing.force_reindex:
                        return existing.to_dict(), False
                    if existing.status == "queued":
                        existing.force_reindex = True
                        existing.message = f"Queued '{existing.filename}' for forced re-indexing."
                        return existing.to_dict(), False
                    # If currently running with force_reindex=False, queue a follow-up re-index.
                    break

            job_id = uuid.uuid4().hex
            job = IngestionJob(
                job_id=job_id,
                filename=path_obj.name,
                file_path=str(path_obj),
                resolved_path=resolved,
                doc_hash=doc_hash,
                force_reindex=force_reindex,
                message=f"Queued '{path_obj.name}' for background ingestion.",
            )
            self._jobs[job_id] = job
            self._job_order.append(job_id)
            self._prune_history_locked()
            self._queue.put(job_id)
            return job.to_dict(), True

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a serialized job record by ID."""
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def list_jobs(self, active_only: bool = False) -> List[Dict[str, Any]]:
        """List tracked jobs ordered newest-first."""
        with self._lock:
            items: List[Dict[str, Any]] = []
            for job_id in reversed(self._job_order):
                job = self._jobs.get(job_id)
                if not job:
                    continue
                if active_only and job.status not in ACTIVE_JOB_STATUSES:
                    continue
                items.append(job.to_dict())
            return items

    def get_latest_job_for_document(
        self,
        filename: str,
        doc_hash: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return the active or most recent job matching a document hash or filename."""
        with self._lock:
            latest_terminal: Optional[IngestionJob] = None
            for job_id in reversed(self._job_order):
                job = self._jobs.get(job_id)
                if not job:
                    continue

                hash_match = bool(doc_hash and job.doc_hash == doc_hash)
                name_match = job.filename == filename
                if not hash_match and not name_match:
                    continue

                if job.status in ACTIVE_JOB_STATUSES:
                    return job.to_dict()

                if latest_terminal is None and (hash_match or doc_hash is None):
                    latest_terminal = job

            return latest_terminal.to_dict() if latest_terminal else None

    def wait_for_job(self, job_id: str, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Block until a job finishes or `timeout` elapses, returning the latest job state."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            event = job.done_event
        event.wait(timeout=timeout)
        return self.get_job(job_id)

    def _prune_history_locked(self) -> None:
        """Evict oldest terminal jobs once tracked job count exceeds `max_history`."""
        if len(self._job_order) <= self._max_history:
            return
        kept: deque[str] = deque()
        excess = len(self._job_order) - self._max_history
        for job_id in self._job_order:
            job = self._jobs.get(job_id)
            if excess > 0 and job and job.status in TERMINAL_JOB_STATUSES:
                self._jobs.pop(job_id, None)
                excess -= 1
            else:
                kept.append(job_id)
        self._job_order = kept

    def _worker_loop(self) -> None:
        """Consume queued job IDs serially until signaled to stop."""
        while not self._stop_event.is_set():
            try:
                job_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if job_id is None:
                self._queue.task_done()
                break

            try:
                if self._stop_event.is_set():
                    with self._lock:
                        job = self._jobs.get(job_id)
                        if job and job.status == "queued":
                            job.status = "error"
                            job.stage = "failed"
                            job.chunk_count = 0
                            job.error = "Ingestion cancelled because server is shutting down."
                            job.message = job.error
                            job.finished_at = _utc_now_iso()
                            job.done_event.set()
                    continue

                self._execute_job(job_id)
            finally:
                self._queue.task_done()

    def _execute_job(self, job_id: str) -> None:
        """Run `IngestionPipeline.ingest_file` for a single job and record telemetry."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.status = "running"
            job.stage = "deduplicating"
            job.started_at = _utc_now_iso()
            job.message = f"Starting ingestion for '{job.filename}'..."
            file_path = job.file_path
            force_reindex = job.force_reindex

        def _on_progress(stage: str, msg: str) -> None:
            with self._lock:
                current = self._jobs.get(job_id)
                if current and current.status == "running":
                    current.stage = stage
                    current.message = msg

        try:
            pipeline = self._get_pipeline()
            result = pipeline.ingest_file(
                file_path,
                force_reindex=force_reindex,
                progress_callback=_on_progress,
            )

            with self._lock:
                job = self._jobs.get(job_id)
                if not job:
                    return
                job.chunk_count = result.chunk_count
                if result.doc_hash:
                    job.doc_hash = result.doc_hash
                job.message = result.message
                job.finished_at = _utc_now_iso()

                if result.status == "error":
                    job.status = "error"
                    job.stage = "failed"
                    job.error = result.message
                elif result.status in {"indexed", "skipped_duplicate"}:
                    job.status = result.status
                    job.stage = "completed"
                    job.error = None
                else:
                    job.status = result.status
                    job.stage = "completed"
                    job.error = None

                job.done_event.set()
                self._prune_history_locked()
        except Exception as exc:
            logger.exception("[IngestionJobManager] Ingestion job %s failed for '%s'", job_id, file_path)
            with self._lock:
                job = self._jobs.get(job_id)
                if not job:
                    return
                job.status = "error"
                job.stage = "failed"
                job.chunk_count = 0
                job.error = str(exc)
                job.message = f"Ingestion failed: {exc}"
                job.finished_at = _utc_now_iso()
                job.done_event.set()
                self._prune_history_locked()


_GLOBAL_JOB_MANAGER: Optional[IngestionJobManager] = None
_JOB_MANAGER_LOCK = threading.RLock()


def get_ingestion_job_manager() -> IngestionJobManager:
    """Return the shared singleton IngestionJobManager instance."""
    global _GLOBAL_JOB_MANAGER
    if _GLOBAL_JOB_MANAGER is None:
        with _JOB_MANAGER_LOCK:
            if _GLOBAL_JOB_MANAGER is None:
                _GLOBAL_JOB_MANAGER = IngestionJobManager()
    return _GLOBAL_JOB_MANAGER
