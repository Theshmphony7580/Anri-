import os

# Prevent OpenBLAS/MKL thread memory exhaustion crashes on Windows
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from functools import lru_cache
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_QDRANT_PATH = str(ROOT_DIR / "qdrant_data")
DEFAULT_PARSE_CACHE_DIR = str(ROOT_DIR / "cache" / "parsed")
DEFAULT_ENV_FILE = str(ROOT_DIR / ".env")


class Settings(BaseSettings):
    """Central application settings loaded from environment or .env file."""

    # --- LLM Provider Selection ---
    LLM_PROVIDER: str = "groq"

    # --- Groq Configuration ---
    GROQ_API_KEY: Optional[str] = None
    GROQ_MODEL: str = "qwen/qwen3.8-27b"
    GROQ_TEMPERATURE: float = 0.3

    # --- Google Gemini Configuration ---
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-3.6-flash"
    GEMINI_EMBEDDING_MODEL: str = "gemini-embedding-001"
    GEMINI_EMBEDDING_DIM: int = 384

    # --- Jina AI Configuration ---
    JINA_API_KEY: Optional[str] = None
    JINA_API_BASE_URL: str = "https://api.jina.ai/v1"
    JINA_EMBEDDING_MODEL: str = "jina-embeddings-v5-text-small"
    JINA_EMBEDDING_DIM: int = 1024
    JINA_RERANKER_MODEL: str = "jina-reranker-v3.5"
    JINA_OCR_MODEL: str = "jina-ocr-v1"
    JINA_VLM_MODEL: str = "jina-vlm"
    JINA_TIMEOUT_SECONDS: float = 45.0

    # --- Embedding Configuration ---
    EMBEDDING_PROVIDER: str = "jina"

    # --- Vision / OCR Configuration ---
    VISION_PROVIDER: str = "jina"
    ENABLE_PER_PAGE_OCR: bool = True

    # --- Qdrant Vector Database (Local Disk Default) ---
    QDRANT_PATH: str = DEFAULT_QDRANT_PATH
    QDRANT_URL: Optional[str] = None
    QDRANT_API_KEY: Optional[str] = None
    QDRANT_COLLECTION_NAME: str = "knowledge_chunks_jina"

    # --- Reranker Configuration (Two-Stage Retrieval) ---
    USE_RERANKER: bool = True
    RERANKER_PROVIDER: str = "jina"
    RERANK_CANDIDATES_K: int = 15

    # --- Ingestion, Chunking & Cache Tuning ---
    DO_OCR: bool = False
    DO_TABLE_STRUCTURE: bool = False
    FORCE_BACKEND_TEXT: bool = True
    GENERATE_PICTURE_IMAGES: bool = False
    CHUNK_MAX_TOKENS: int = 650
    CHUNK_OVERLAP_TOKENS: int = 80
    ENABLE_PARSE_CACHE: bool = True
    PARSE_CACHE_DIR: str = DEFAULT_PARSE_CACHE_DIR
    CONFIDENCE_THRESHOLD: float = 0.70
    RETRIEVAL_TOP_K: int = 5
    ALLOW_MOCK_FALLBACK: bool = False

    # --- Deployment Environment & LangSmith Observability ---
    ANRI_ENV: str = "development"
    LANGSMITH_TRACING: bool = False
    LANGSMITH_API_KEY: Optional[str] = None
    LANGSMITH_PROJECT: str = "anri-rag"
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"
    LANGSMITH_TRACING_BACKGROUND: bool = True

    model_config = SettingsConfigDict(
        env_file=(DEFAULT_ENV_FILE, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached singleton instance of Settings."""
    return Settings()
