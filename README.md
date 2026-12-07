<a id="top"></a>

<div align="center">
  <h1>ANRI</h1>
  <p><strong>Enterprise Document RAG Agent</strong></p>
  <p>Retrieve evidence. Rerank with precision. Refine the query. Answer with citations.</p>
  <p>
    <a href="#installation--setup">Get started</a> ·
    <a href="#system-architecture">Architecture</a> ·
    <a href="#environment-variables-reference">Configuration</a> ·
    <a href="#rest-api-reference">API reference</a> ·
    <a href="SYSTEM_DESIGN.md">System design</a>
  </p>
</div>

---

ANRI is a self-correcting Retrieval-Augmented Generation system built with **LangGraph**, **IBM Docling**, **Jina AI**, and **Qdrant**. It pairs structure-aware local document parsing and hash-keyed parse caching with Jina AI cloud embeddings, listwise reranking, and per-page OCR, surfaced through a **Precision Observability Console** showing real-time node traces, latency, scores, and streamed answer tokens.

## Contents

| Build & run | Understand & operate |
| --- | --- |
| [Installation & setup](#installation--setup) | [Key features](#key-features) · [Tech stack](#tech-stack) |
| [Running the application](#running-the-application) | [System architecture](#system-architecture) · [Repository structure](#repository-structure) |
| [Environment variables](#environment-variables-reference) | [Technical deep dive](#core-technical-deep-dive) · [REST API](#rest-api-reference) |
| [Automated testing](#automated-testing) | [Deployment notes](#deployment-notes) · [Troubleshooting](#troubleshooting-guide) · [License](#license) |

## Key Features

- **Self-correcting retrieval:** Intent triage (`direct` vs. `retrieval`), LLM evidence grading (`0.70` gate), and up to two query rewrites before grounded synthesis or truthful refusal.
- **Two-stage Jina AI search:** Asymmetric `jina-embeddings-v5-text-small` (`1024`-dim, `retrieval.query` / `retrieval.passage`) retrieves `15` Qdrant candidates; listwise `jina-reranker-v3.5` prunes to the top `5`.
- **Structure-aware ingestion & per-page OCR:** IBM Docling (`do_ocr=False`) parses layout, headings, and tables (`pypdf` / Markdown heading splitter strictly as fallback); only PDF pages without a text layer (`< 20` non-whitespace characters, skipping blank pages) are sent to `jina-ocr-v1`.
- **Parse caching & deterministic chunking:** Raw parsed blocks are cached atomically under `cache/parsed/{doc_hash}.json`, merged along `section_path` boundaries, split to `650` tokens (`80`-token overlap), and assigned deterministic `{doc_hash}_{page_range}_{index:04d}` IDs.
- **Flexible storage & safety:** Supports local disk Qdrant (`./qdrant_data`), in-memory (`:memory:`), or Qdrant Cloud (`QDRANT_URL`), with thread-safe `RLock` access and strict vector dimension protection.
- **Real-time observability:** FastAPI + SSE streaming console (`/api/query/stream`) displaying circuit node execution, node latency, confidence gauge, cryptographic SHA-256 document ledger, and chunk inspection cards.

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Core Runtime** | Python `3.12` (`>=3.12,<3.13`), `uv`, `tiktoken` (`cl100k_base` token counting) |
| **Agentic Orchestration** | LangGraph, LangChain Core |
| **Vector Storage** | Qdrant (`qdrant-client`: local disk, `:memory:`, or Qdrant Cloud) |
| **Embeddings** | Jina AI `jina-embeddings-v5-text-small` (`1024`-dim via `/v1/embeddings`) or Gemini `gemini-embedding-001` |
| **Reranking** | Jina AI `jina-reranker-v3.5` (listwise via `/v1/rerank`) |
| **LLM Inference** | Groq REST API (`qwen/qwen3.8-27b`) & Google Gemini REST API (`gemini-3.6-flash`) |
| **Document Parsing & OCR** | IBM Docling (`HierarchicalChunker`), `pypdf`, `pypdfium2`, Jina `jina-ocr-v1` / `jina-vlm` (or Gemini Vision) |
| **API & Dashboard** | FastAPI, Uvicorn, `httpx` (pooled clients), Vanilla CSS/JS SPA |

## System Architecture

The diagrams below reflect the **current codebase** (see [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md) for sequence diagrams and node-level contracts). Retrieval uses dense Cosine search followed by Jina reranking; sparse BM25 + reciprocal rank fusion is not part of the active runtime pipeline.

### 1. Query and self-correction flow

`triage_node` routes conversational queries to a direct response and technical queries to the two-stage retrieval loop. Low evidence sufficiency (`< 0.70`) triggers up to two query rewrites before generating a cited answer or refusal.

```mermaid
flowchart TD
    Input(["User question"]) --> Triage["00 // Triage node (LLM JSON intent)"]
    Triage -->|"intent == direct"| Direct["Direct generate node (confidence = 1.0)"]
    Triage -->|"intent == retrieval"| Retrieve["01 // Retrieve node (Jina retrieval.query + Qdrant Top-15)"]
    Retrieve --> Rerank["01.5 // Rerank node (Jina Reranker v3.5 -> Top-5)"]
    Rerank --> Grade["02 // Grade node (LLM evidence score 0.00 - 1.00)"]
    Grade --> Gate{"Confidence >= 0.70?"}
    Gate -->|"Yes"| Generate["03 // Generate node (Answer with source citations)"]
    Gate -->|"No and retries < 2"| Rewrite["Rewrite node (retry_count += 1)"]
    Rewrite --> Retrieve
    Gate -->|"No and retries >= 2"| Refuse["03 // Generate node (Insufficient-evidence refusal)"]
    Direct --> Output(["Final response"])
    Generate --> Output
    Refuse --> Output
```

### 2. Document ingestion flow

Documents are deduplicated by SHA-256 and cached as pre-chunk blocks by content hash so re-chunking or re-embedding skips re-parsing and OCR calls.

```mermaid
flowchart TD
    Upload(["Document or image"]) --> Hash["Compute SHA-256 (doc_hash)"]
    Hash --> Duplicate{"Already in Qdrant? (unless force_reindex)"}
    Duplicate -->|"Yes"| Skip(["Skip duplicate"])
    Duplicate -->|"No"| Cache{"Parse cache hit? (cache/parsed/{doc_hash}.json)"}
    Cache -->|"Yes"| Chunk["Heading-first token chunking (650 tokens, overlap 80)"]
    Cache -->|"No"| Type{"Standalone image?"}
    Type -->|"Yes"| Vision["Jina VLM / OCR (describe_figure)"]
    Type -->|"No"| Parse["Docling primary (pypdf / heading fallback)"]
    Parse --> OCR{"PDF page < 20 chars?"}
    OCR -->|"Yes (non-blank)"| PageOCR["Per-page Jina OCR (jina-ocr-v1 via pypdfium2)"]
    OCR -->|"No"| SaveCache["Save raw blocks atomically to parse cache"]
    PageOCR --> SaveCache
    Vision --> SaveCache
    SaveCache --> Chunk
    Chunk --> IDs["Deterministic IDs ({doc_hash}_{page_range}_{idx:04d})"]
    IDs --> Dense["Jina Embeddings (retrieval.passage, 1024-dim)"]
    Dense --> Qdrant[("Qdrant (Local disk or Qdrant Cloud)")]
    Qdrant --> Done(["Document indexed"])
```

## Repository Structure

<details>
<summary>Browse the project layout</summary>

```text
anri/
├── main.py                            # Local Uvicorn launcher (http://127.0.0.1:8000)
├── test_agent_graph.py                # End-to-end LangGraph integration test script
├── list_gemini_models.py              # Utility to inspect Gemini API models & quotas
├── pyproject.toml                     # uv project configuration and dependencies
├── uv.lock                            # Locked dependency graph
├── .env.example                       # Environment variable template
├── SYSTEM_DESIGN.md                   # Detailed architecture & step-by-step data flows
├── QDRANT_CLOUD_MIGRATION_GUIDE.md    # Guide for migrating from local Qdrant to Qdrant Cloud
├── scripts/
│   └── check_qdrant_cloud.py          # Read-only Qdrant Cloud connectivity checker
├── data/                              # Uploaded & local source documents (git-ignored)
├── cache/parsed/                      # SHA-256 keyed JSON parse cache (git-ignored)
├── qdrant_data/                       # Default local Qdrant disk storage (git-ignored)
└── src/
    ├── config.py                      # Pydantic Settings loader with OpenBLAS guards
    ├── schemas.py                     # DocumentChunk, QueryRequest, QueryResponse contracts
    ├── agent/
    │   ├── graph.py                   # LangGraph StateGraph assembly & compilation
    │   ├── llm.py                     # Pooled fail-loud REST & SSE streaming client (Groq / Gemini)
    │   ├── nodes.py                   # Node executors (triage, retrieve, rerank, grade, rewrite, generate)
    │   ├── prompts.py                 # Grounding, grading, rewriting, and triage prompts
    │   ├── reranker.py                # Pooled JinaReranker (/v1/rerank) singleton
    │   └── state.py                   # RAGState TypedDict contract
    ├── ingestion/
    │   ├── embeddings.py              # Pooled JinaEmbedder (/v1/embeddings) & GeminiEmbedder
    │   ├── parser.py                  # Docling primary parser, per-page OCR trigger, hash cache & token chunker
    │   ├── pipeline.py                # IngestionPipeline orchestrator (SHA-256 dedup & safe re-index)
    │   └── vision.py                  # VLMVisionCaptioner (Jina OCR/VLM & Gemini Vision)
    ├── storage/
    │   └── vector_store.py            # Thread-safe QdrantVectorStore singleton & dim guard
    └── dashboard/
        ├── jobs.py                    # Bounded background IngestionJobManager queue & status registry
        ├── server.py                  # FastAPI telemetry service, async upload/ingest & SSE query routes
        └── static/
            ├── index.html             # Precision Observability Console UI
            ├── style.css              # Console styling
            └── app.js                 # Telemetry polling, job status tracking, SSE streaming & chunk drawer
```

</details>

## Prerequisites

- **Python:** `3.12` (`>=3.12,<3.13`)
- **Package Manager:** [uv](https://github.com/astral-sh/uv) (recommended) or standard `pip`
- **API Keys:**
  - [Jina AI API Key](https://jina.ai/api-dashboard/key-manager) — Required for default embeddings (`jina-embeddings-v5-text-small`), reranking (`jina-reranker-v3.5`), and OCR/VLM (`jina-ocr-v1` / `jina-vlm`)
  - [Groq API Key](https://console.groq.com/) — Required when `LLM_PROVIDER=groq` (default)
  - [Google Gemini API Key](https://aistudio.google.com/) — Required when using `LLM_PROVIDER=gemini`, `EMBEDDING_PROVIDER=gemini`, or `VISION_PROVIDER=gemini`
- **Vector Store:** Local disk (`./qdrant_data`) works with zero external setup, or set `QDRANT_URL` + `QDRANT_API_KEY` for [Qdrant Cloud](QDRANT_CLOUD_MIGRATION_GUIDE.md)

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Theshmphony7580/Anri-.git
cd Anri-
```

### 2. Set Up Virtual Environment & Dependencies

Create the virtual environment and install dependencies with `uv`:

```bash
uv venv --python 3.12
uv sync
```

Activate the environment when running scripts directly:

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Configure Environment Variables

Copy [`.env.example`](.env.example) to `.env`:

- **Windows (PowerShell):**
  ```powershell
  Copy-Item .env.example .env
  ```
- **Linux / macOS:**
  ```bash
  cp .env.example .env
  ```

Populate your API keys and provider settings in `.env`:

```ini
# Primary LLM Engine
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=qwen/qwen3.8-27b
GROQ_TEMPERATURE=0.3

# Optional Gemini Fallback / Vision / Embeddings
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.6-flash

# Jina AI (Embeddings, Reranker, OCR/VLM)
JINA_API_KEY=your_jina_api_key_here
JINA_EMBEDDING_MODEL=jina-embeddings-v5-text-small
JINA_EMBEDDING_DIM=1024
JINA_RERANKER_MODEL=jina-reranker-v3.5
JINA_OCR_MODEL=jina-ocr-v1
JINA_VLM_MODEL=jina-vlm
EMBEDDING_PROVIDER=jina
RERANKER_PROVIDER=jina
VISION_PROVIDER=jina
ENABLE_PER_PAGE_OCR=true

# Qdrant Vector Database (leave QDRANT_URL empty for local ./qdrant_data)
QDRANT_PATH=./qdrant_data
QDRANT_URL=
QDRANT_API_KEY=
QDRANT_COLLECTION_NAME=knowledge_chunks_jina

# Chunking, Cache & RAG Controls
CHUNK_MAX_TOKENS=650
CHUNK_OVERLAP_TOKENS=80
ENABLE_PARSE_CACHE=true
USE_RERANKER=true
RERANK_CANDIDATES_K=15
RETRIEVAL_TOP_K=5
CONFIDENCE_THRESHOLD=0.70

# LangSmith Observability (local .env or deployed host env vars)
ANRI_ENV=development
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT=anri-rag
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

If using Qdrant Cloud, verify cluster connectivity before starting the server:

```bash
.venv\Scripts\python.exe scripts\check_qdrant_cloud.py
```

## Running the Application

### 1. Start the Precision Observability Console

```bash
.venv\Scripts\python.exe main.py
```

*(On Linux/macOS: `python main.py` or `uv run main.py`.)*

Because embeddings, reranking, and OCR run via Jina AI APIs, startup initializes Qdrant and compiles the LangGraph workflow immediately without loading local embedding or reranker weights into RAM. Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** and confirm the top ribbon displays `jina-embeddings-v5-text-small [API]` and `jina-reranker-v3.5 [API]`.

### 2. Ingest Documents

- **Via Web Console:** Drag and drop `.pdf`, `.docx`, `.md`, `.txt`, or image files (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`) into the upload zone, or click `INGEST` / `RE-INDEX` on existing files in `data/`.
- **Via Python API:**
  ```python
  import sys
  sys.path.insert(0, "src")

  from ingestion.pipeline import IngestionPipeline

  pipeline = IngestionPipeline()
  result = pipeline.ingest_file("data/sample_document.pdf")
  print(f"Status: {result.status} | Chunks: {result.chunk_count}")
  ```

### 3. Query the Agent

- **Via Web Console:** Submit a question in the console input bar to watch real-time node transitions, answer token streaming, and retrieved chunk scores (`Cosine` + `Rerank`).
- **Via Python API:**
  ```python
  import sys
  sys.path.insert(0, "src")

  from agent.graph import run_rag_query

  response = run_rag_query("What are the key architectural layers?")
  print("Answer:", response.answer)
  print("Confidence:", response.confidence)
  for src in response.sources:
      print(f"- {src.metadata.get('source_file')} | pages={src.metadata.get('page_numbers')} | section={src.metadata.get('section_path')}")
  ```

## Environment Variables Reference

All settings are defined in [`src/config.py`](src/config.py):

| Variable | Type | Default | Description |
| --- | --- | --- | --- |
| `LLM_PROVIDER` | string | `"groq"` | Active LLM inference provider (`"groq"` or `"gemini"`). |
| `GROQ_API_KEY` | string | `None` | API key for Groq OpenAI-compatible chat completions. |
| `GROQ_MODEL` | string | `"qwen/qwen3.8-27b"` | Groq model identifier. |
| `GROQ_TEMPERATURE` | float | `0.3` | Sampling temperature used across agent LLM calls. |
| `GEMINI_API_KEY` | string | `None` | Google AI Studio key for Gemini LLM, embeddings, or Vision. |
| `GEMINI_MODEL` | string | `"gemini-3.6-flash"` | Gemini chat/vision model identifier. |
| `GEMINI_EMBEDDING_MODEL` | string | `"gemini-embedding-001"` | Gemini embedding model when `EMBEDDING_PROVIDER="gemini"`. |
| `GEMINI_EMBEDDING_DIM` | int | `384` | Output dimension used for Gemini embeddings. |
| `JINA_API_KEY` | string | `None` | Bearer token for Jina AI `/v1/embeddings`, `/v1/rerank`, and `/v1/chat/completions`. |
| `JINA_API_BASE_URL` | string | `"https://api.jina.ai/v1"` | Base URL for Jina AI Search Foundation APIs. |
| `JINA_EMBEDDING_MODEL` | string | `"jina-embeddings-v5-text-small"` | Jina embedding model (`v5-text-small`, `v5-text-nano`, `v5-omni-*`, etc.). |
| `JINA_EMBEDDING_DIM` | int | `1024` | Output dimension (`1024` for `v5-text-small`; `768` for `v5-text-nano`). |
| `JINA_RERANKER_MODEL` | string | `"jina-reranker-v3.5"` | Jina reranker model (`jina-reranker-v3.5`, `jina-reranker-v3`, etc.). |
| `JINA_OCR_MODEL` | string | `"jina-ocr-v1"` | Jina OCR model used on PDF pages lacking a text layer. |
| `JINA_VLM_MODEL` | string | `"jina-vlm"` | Jina vision-language model used for figure/diagram descriptions. |
| `JINA_TIMEOUT_SECONDS` | float | `45.0` | HTTP request timeout for pooled Jina API calls. |
| `EMBEDDING_PROVIDER` | string | `"jina"` | Active embedding backend (`"jina"` or `"gemini"`). |
| `VISION_PROVIDER` | string | `"jina"` | Active OCR/VLM backend (`"jina"` or `"gemini"`). |
| `ENABLE_PER_PAGE_OCR` | bool | `true` | Send only textless (`< 20` chars), non-blank PDF pages to OCR. |
| `QDRANT_PATH` | string | `"./qdrant_data"` | Local disk directory for Qdrant when `QDRANT_URL` is unset. |
| `QDRANT_URL` | string | `None` | Remote Qdrant server or Qdrant Cloud URL. |
| `QDRANT_API_KEY` | string | `None` | API key for remote Qdrant or Qdrant Cloud. |
| `QDRANT_COLLECTION_NAME` | string | `"knowledge_chunks_jina"` | Target Qdrant collection name. |
| `USE_RERANKER` | bool | `true` | Enables/disables the second-stage `rerank_node`. |
| `RERANKER_PROVIDER` | string | `"jina"` | Reranker provider (`"jina"`). |
| `RERANK_CANDIDATES_K` | int | `15` | Number of candidate chunks fetched from Qdrant before reranking. |
| `DO_OCR` | bool | `false` | Keeps Docling's built-in OCR disabled (per-page Jina OCR runs instead). |
| `DO_TABLE_STRUCTURE` | bool | `false` | Enables Docling table-structure analysis. |
| `FORCE_BACKEND_TEXT` | bool | `true` | Instructs Docling PDF pipeline to prefer native PDF text layers. |
| `GENERATE_PICTURE_IMAGES` | bool | `false` | Enables cropping PDF figures for `describe_figure()` captioning. |
| `CHUNK_MAX_TOKENS` | int | `650` | Maximum tokens per chunk after `section_path` grouping. |
| `CHUNK_OVERLAP_TOKENS` | int | `80` | Token overlap across split sub-chunks. |
| `ENABLE_PARSE_CACHE` | bool | `true` | Enables SHA-256 keyed parse caching under `PARSE_CACHE_DIR`. |
| `PARSE_CACHE_DIR` | string | `"./cache/parsed"` | Directory storing cached pre-chunk document JSON files. |
| `CONFIDENCE_THRESHOLD` | float | `0.70` | Minimum `grade_node` score (`0.0–1.0`) required to generate an answer. |
| `RETRIEVAL_TOP_K` | int | `5` | Number of top reranked chunks passed to `grade_node` and `generate_node`. |
| `ALLOW_MOCK_FALLBACK` | bool | `false` | Never affects `LLMClient` or embeddings (which always fail loudly); gates optional offline fallback only in `reranker.py` / `vision.py`. |
| `ANRI_ENV` | string | `"development"` | Runtime environment tag (`development`, `staging`, `production`) attached to LangSmith traces and `/api/stats`. |
| `LANGSMITH_TRACING` | bool | `false` | Enables persistent LangSmith tracing for LangGraph nodes, LLM calls, embeddings, Qdrant search, and reranking. |
| `LANGSMITH_API_KEY` | string | `None` | LangSmith API key used locally via `.env` or in deployed host secrets. |
| `LANGSMITH_PROJECT` | string | `"anri-rag"` | Target LangSmith project name for organizing traces across environments. |
| `LANGSMITH_ENDPOINT` | string | `"https://api.smith.langchain.com"` | LangSmith API endpoint (`https://eu.api.smith.langchain.com` for EU workspaces). |
| `LANGSMITH_TRACING_BACKGROUND` | bool | `true` | Uses non-blocking background batching (`false` flushes synchronously on serverless hosts). |

## Core Technical Deep Dive

### 1. Intent Classification & Triage

Incoming questions enter `triage_node` (`TRIAGE_SYSTEM_PROMPT` in `src/agent/prompts.py`):
- **Direct queries** (greetings, small talk, capability questions): Routed to `direct_generate_node` with `confidence_score = 1.0`, bypassing embeddings, Qdrant, and reranking.
- **Technical / factual queries** (or non-JSON triage output): Routed to `retrieve_node`. Configuration or provider failures (`LLMError`) propagate immediately without invoking retrieval.

### 2. Two-Stage Retrieval with Jina AI

1. **Stage 1 — Dense Vector Search:** `JinaEmbedder` encodes the query with `task="retrieval.query"` (`1024`-dim) and fetches up to `15` Cosine candidates from Qdrant. Documents are indexed with `task="retrieval.passage"` in batches of up to `64`.
2. **Stage 2 — Listwise Reranking:** `JinaReranker` submits the query and candidate texts (batched `<= 64`, `return_documents=False`) to `/v1/rerank` using `jina-reranker-v3.5`, validates returned indices and finite scores, annotates `chunk.metadata["rerank_score"]`, and keeps the top `5`.

### 3. Per-Page OCR, Parse Cache & Deterministic Chunking

- **Single parser per file:** Docling runs first; `pypdf` (for PDFs) or a Markdown heading parser runs strictly as fallback only if Docling fails.
- **Selective per-page OCR:** If a PDF page yields `< 20` non-whitespace characters, `pypdfium2` renders just that page (`scale=2.0`), skips uniformly blank pages, and sends non-blank pages to `jina-ocr-v1` (retrying `429`/`5xx` up to 3 attempts).
- **Hash-keyed parse cache:** Pre-chunk blocks + settings signature are atomically written to `cache/parsed/{doc_hash}.json`, allowing chunk size experiments without re-running Docling or re-paying OCR costs.
- **Heading-first, token-bounded chunks:** Text blocks sharing the same `section_path` merge up to `650` tokens (keeping tables and figures isolated), then split with `80`-token overlap and deterministic IDs (`{doc_hash}_{page_range}_{index:04d}`, using `p0` for non-paged `.md`/`.txt` files).

### 4. Self-Correction & Grading

`grade_node` serializes the top `5` chunks as a JSON array (isolating untrusted text from system instructions) and asks the LLM for an evidence-sufficiency score (`0.00–1.00`):
- **Score `>= 0.70`:** `generate_node` synthesizes a grounded answer (streaming tokens over SSE when enabled) with `[Source: <filename>, Page <number>]` or `[Source: <filename>, Section: <section_path>]` citations.
- **Score `< 0.70` and `retry_count < 2`:** `rewrite_node` preserves exact technical identifiers/errors/versions and loops back to `retrieve_node`.
- **Score `< 0.70` after `2` retries:** `generate_node` outputs `FALLBACK_REFUSAL_TEMPLATE` stating the insufficient-evidence score and threshold.

### 5. Concurrency & Vector Dimension Protection

- **Thread safety:** `QdrantVectorStore`, `JinaEmbedder`, `JinaReranker`, and `VLMVisionCaptioner` use `threading.RLock` singletons and pooled `httpx.Client` connections, avoiding Qdrant local file lock contention (`portalocker.exceptions.AlreadyLocked`).
- **Dimension guard:** `QdrantVectorStore.ensure_collection()` inspects existing collections before indexing or searching and raises an explicit `ValueError` on vector dimension mismatches (for example, `384`d vs. `1024`d) without deleting existing vectors.

## REST API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/stats` | Returns document count, Qdrant vector count, vector dim, collection name, active embedding/reranker/vision/LLM models, `[API]` device tags, and `chunk_max_tokens`. |
| `GET` | `/api/documents` | Scans `data/` and returns file sizes, SHA-256 digests, and Qdrant indexing status (`has_doc_hash`). |
| `POST` | `/api/upload` | Multipart upload to `data/` (sanitized, streamed to temp file + SHA-256 off the event loop); returns `202 Accepted` with a queued `job_id` when `auto_ingest=true`. |
| `POST` | `/api/ingest` | Queues a file in `data/` for background ingestion (`202 Accepted` by default, or pass `?wait=true` to block). Payload: `{"filename": "doc.pdf", "force_reindex": false}`. |
| `GET` | `/api/ingest/jobs` | Lists active and recently completed background ingestion jobs (supports `?active_only=true`). |
| `GET` | `/api/ingest/jobs/{job_id}` | Returns status, stage (`deduplicating`/`parsing`/`embedding`/`upserting`), chunk count, and error telemetry for one job. |
| `POST` | `/api/query` | Runs the LangGraph workflow synchronously and returns final answer, confidence, latency, `steps_trace`, and `retrieved_chunks` (maps blank questions to `400`, missing keys to `503`, `429` rate limits to `429`, and provider failures to `502`). Payload: `{"question": "..."}`. |
| `POST` | `/api/query/stream` | Streams SSE events (`{"event": "token", ...}`, `{"event": "complete", "trace": ...}`, or structured `{"event": "error", "detail": ..., "partial": ...}`). Payload: `{"question": "..."}`. |

## Automated Testing

[`test_agent_graph.py`](test_agent_graph.py) provides an integration test covering `direct` triage routing, high-confidence 2-stage retrieval + reranking, `QueryResponse` schema output, and max-retry refusal (`run_agent_tests()`). It executes against your configured `.env` providers and Qdrant collection:

```bash
.venv\Scripts\python.exe test_agent_graph.py
```

## Deployment Notes

ANRI is currently configured for **local workstation development** (`127.0.0.1:8000`):
- FastAPI enables `allow_origins=["*"]` with no API authentication or upload size/type restrictions.
- `POST /api/upload` and `POST /api/ingest` execute asynchronously on a bounded single-worker in-process queue (`IngestionJobManager` in `src/dashboard/jobs.py`); queued jobs do not survive process restarts, though source files remain in `data/`.
- No `Dockerfile` or CI/CD config is included yet; if deploying remotely, run as a persistent container (`>= 2 GB` RAM for Docling + CPU PyTorch) backed by Qdrant Cloud (`QDRANT_URL` + `QDRANT_API_KEY`), with `uvicorn` bound to `0.0.0.0:$PORT` and added API authentication/CORS restrictions.
- **Deployed LangSmith Monitoring:** Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` (e.g. `anri-prod`), and `ANRI_ENV=production` in your hosting platform's environment secrets (never bake real keys into Docker images). Keep `LANGSMITH_TRACING_BACKGROUND=true` on container hosts—FastAPI's `lifespan` shutdown calls `flush_langsmith_traces()` (`wait_for_all_tracers()`) before exit—or set `LANGSMITH_TRACING_BACKGROUND=false` on serverless hosts.

## Troubleshooting Guide

### 1. Vector Dimension Mismatch on Qdrant Startup

**Symptom:** `ValueError: Vector dimension mismatch for Qdrant collection '...': the existing collection uses 384 dimensions, but the configured embedding model uses 1024.`

**Fix:** Your `.env` still points `QDRANT_COLLECTION_NAME` at a legacy 384-dim collection. Change `QDRANT_COLLECTION_NAME` in `.env` to a fresh collection name (such as `knowledge_chunks_jina` or `Anri_jina`), restart the server, and re-ingest documents from `data/`.

### 2. Missing `JINA_API_KEY` or Embedding Failure

**Symptom:** `ValueError: [JinaEmbedder] JINA_API_KEY is not configured` or `RuntimeError: [JinaEmbedder] Embedding API call failed`.

**Fix:** Mock embeddings were removed intentionally so Qdrant is never polluted with synthetic vectors. Verify `JINA_API_KEY` in `.env` (no quotes/extra whitespace) and check your Jina quota/network access.

### 3. OpenBLAS Memory Allocation Crash on Windows

**Symptom:** `OpenBLAS : BLAS : Program is Terminated. Because you tried to allocate more memory than system limit.`

**Fix:** Docling's transitive PyTorch/NumPy libraries can exhaust Windows thread memory without thread caps. [`main.py`](main.py), [`src/config.py`](src/config.py), and [`src/dashboard/server.py`](src/dashboard/server.py) enforce `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` before imports.

### 4. Qdrant Local File Lock Contention

**Symptom:** `portalocker.exceptions.AlreadyLocked: .../qdrant_data/meta.json`

**Fix:** Only one process may open local disk `./qdrant_data` at a time. Close duplicate server/script processes, or configure `QDRANT_URL` and `QDRANT_API_KEY` to use Qdrant Cloud.

## License

This README declares **Apache-2.0** licensing (no `LICENSE` file is currently present in this checkout). Note that several Jina AI v5/v3/OCR model weights referenced for API or self-hosted use carry `CC-BY-NC-4.0` model licenses on Hugging Face; verify Jina AI / Elastic terms for commercial workloads.

---

<div align="center">
  <p><strong>ANRI</strong> · Enterprise Document RAG Agent</p>
  <p>
    <a href="SYSTEM_DESIGN.md">System design</a> ·
    <a href="QDRANT_CLOUD_MIGRATION_GUIDE.md">Qdrant Cloud guide</a> ·
    <a href="https://github.com/Theshmphony7580/Anri-/issues">Report an issue</a> ·
    <a href="#top">Back to top ↑</a>
  </p>
</div>
