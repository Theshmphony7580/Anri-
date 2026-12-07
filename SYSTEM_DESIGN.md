# ANRI — Current System Design & Step-by-Step Architecture

> **Source of Truth:** Derived directly from the active codebase in `src/`, `main.py`, `pyproject.toml`, and `.env.example` (post-Jina AI migration and dead local-model cleanup).

---

## 1. System Overview & Active Stack

ANRI is a self-correcting Retrieval-Augmented Generation (RAG) system combining **local layout-aware document parsing**, **Jina AI cloud foundation models** (embeddings, reranking, OCR/VLM), **Qdrant vector storage**, a **LangGraph state machine**, **Groq / Gemini LLM inference**, and a **FastAPI + SSE observability console**.

| Layer | Active Technology / Default Model | Primary Source File |
| :--- | :--- | :--- |
| **Runtime & Packaging** | Python `>=3.12,<3.13`, `uv`, FastAPI, Uvicorn | [`main.py`](main.py), [`pyproject.toml`](pyproject.toml) |
| **Configuration** | `pydantic-settings` (`Settings` singleton via `@lru_cache`) | [`src/config.py`](src/config.py) |
| **Document Parsing** | IBM Docling (`HierarchicalChunker`, `do_ocr=False`) primary; `pypdf` / Markdown heading splitter fallback | [`src/ingestion/parser.py`](src/ingestion/parser.py) |
| **Per-Page OCR & VLM** | Jina AI `/v1/chat/completions` (`jina-ocr-v1` page OCR, `jina-vlm` figure description; Gemini Vision option) | [`src/ingestion/vision.py`](src/ingestion/vision.py) |
| **Dense Embeddings** | Jina AI `/v1/embeddings` (`jina-embeddings-v5-text-small`, 1024-dim, `retrieval.query` / `retrieval.passage`; Gemini option) | [`src/ingestion/embeddings.py`](src/ingestion/embeddings.py) |
| **Vector Store** | Qdrant (`QdrantClient`, Cosine metric, local `./qdrant_data` or Qdrant Cloud via `QDRANT_URL`) | [`src/storage/vector_store.py`](src/storage/vector_store.py) |
| **Second-Stage Reranker** | Jina AI `/v1/rerank` (`jina-reranker-v3.5`, listwise scoring) | [`src/agent/reranker.py`](src/agent/reranker.py) |
| **Agent Orchestrator** | LangGraph `StateGraph(RAGState)` (`triage` → `retrieve` → `rerank` → `grade` → `rewrite`/`generate`) | [`src/agent/graph.py`](src/agent/graph.py), [`src/agent/nodes.py`](src/agent/nodes.py) |
| **LLM Inference** | Groq (`qwen/qwen3.8-27b`) default or Google Gemini (`gemini-3.6-flash` fallback cascade) | [`src/agent/llm.py`](src/agent/llm.py), [`src/agent/prompts.py`](src/agent/prompts.py) |
| **Observability UI & API** | FastAPI REST + SSE (`/api/query/stream`) + Vanilla JS/HTML/CSS SPA | [`src/dashboard/server.py`](src/dashboard/server.py), [`src/dashboard/static/app.js`](src/dashboard/static/app.js) |

---

## 2. End-to-End Component Topology

```mermaid
flowchart LR
    UI["Web Console SPA (index.html + app.js)"] -->|"REST & SSE"| API["FastAPI Server (server.py)"]
    API -->|"Upload / Ingest"| PIPE["IngestionPipeline (pipeline.py)"]

    subgraph INGEST["Document Ingestion & Indexing"]
        PIPE -->|"SHA-256"| HASH["Deduplication Check"]
        PIPE -->|"Parse"| PARSER["DocumentParser (Docling / pypdf fallback)"]
        PARSER <-->|"Read/Write JSON"| CACHE[("cache/parsed/{doc_hash}.json")]
        PARSER -->|"Textless PDF pages / Figures"| VISION["VLMVisionCaptioner (jina-ocr-v1 / jina-vlm)"]
        PARSER -->|"Token-bounded heading chunks"| EMB["JinaEmbedder (retrieval.passage, 1024d)"]
    end

    EMB -->|"Upsert PointStruct"| QDRANT[("Qdrant Vector Store (Cosine, 1024d)")]
    HASH -->|"has_doc_hash()"| QDRANT

    subgraph AGENT["LangGraph Reasoning State Machine"]
        API -->|"graph.stream(updates, custom)"| TRIAGE["00 // triage_node (LLM JSON)"]
        TRIAGE -->|"direct"| DIRECT["direct_generate_node"]
        TRIAGE -->|"retrieval"| RETRIEVE["01 // retrieve_node (Jina retrieval.query + Qdrant Top-15)"]
        RETRIEVE --> RERANK["01.5 // rerank_node (Jina Reranker v3.5 Top-5)"]
        RERANK --> GRADE["02 // grade_node (LLM JSON 0.0-1.0)"]
        GRADE -->|"score < 0.70 and retries < 2"| REWRITE["rewrite_node"]
        REWRITE --> RETRIEVE
        GRADE -->|"score >= 0.70 or retries >= 2"| GEN["03 // generate_node (Answer or Refusal)"]
    end

    RETRIEVE <-->|"query_points(limit=15)"| QDRANT
    TRIAGE -.-> LLM["LLMClient (Groq / Gemini)"]
    DIRECT -.-> LLM
    GRADE -.-> LLM
    REWRITE -.-> LLM
    GEN -.-> LLM
    RERANK -.-> JR["JinaReranker (/v1/rerank)"]
```

---

## 3. Startup & Initialization Lifecycle

Entry point [`main.py`](main.py) starts Uvicorn (`127.0.0.1:8000`, `reload=True`) targeting `dashboard.server:app`:

1. **Windows BLAS Thread Guard:** Before importing numerical or Docling bindings, [`main.py`](main.py), [`src/config.py`](src/config.py), and [`src/dashboard/server.py`](src/dashboard/server.py) enforce `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, and `NUMEXPR_NUM_THREADS=1` (`os.environ.setdefault` in `config.py`/`server.py`; direct assignment in `main.py`).
2. **Settings Load:** `get_settings()` in [`src/config.py`](src/config.py) reads `.env` via `pydantic-settings` and caches the singleton `Settings` instance.
3. **Module-Load Vector Store Initialization:** `_SHARED_VECTOR_STORE = get_vector_store()` initializes the thread-safe `QdrantVectorStore` singleton (`threading.RLock` preventing file-lock contention on local disk `qdrant_data`).
4. **Collection & Dimension Guard (`ensure_collection`):**
   - Connects to `QDRANT_URL` (remote/Cloud) if set, otherwise opens local disk `QDRANT_PATH`.
   - Sets expected `vector_dim` from `EMBEDDING_PROVIDER` (`1024` for `jina`, `384` for `gemini`).
   - If the collection already exists, inspects vector size and raises `ValueError` on mismatch rather than deleting data.
   - If missing, creates the collection (`Distance.COSINE`) and, in remote mode, creates a `KEYWORD` payload index on `doc_hash`.
5. **FastAPI `lifespan()` Initialization:** Initializes `get_vector_store()`, instantiates `get_embedder()` (`JinaEmbedder` / `GeminiEmbedder`) and `get_reranker()` (`JinaReranker` when `USE_RERANKER=True`) without loading any local ML weights, and compiles/caches the LangGraph workflow (`get_rag_graph()`).

---

## 4. Document Ingestion Pipeline (Step-by-Step)

Documents enter via `POST /api/upload` (writes multipart upload to `data/<safe_filename>` using `Path(filename).name`, optionally auto-ingesting), `POST /api/ingest`, or `IngestionPipeline.ingest_file(file_path, force_reindex)` in [`src/ingestion/pipeline.py`](src/ingestion/pipeline.py).

```mermaid
sequenceDiagram
    autonumber
    participant Client as Dashboard / Caller
    participant Pipe as IngestionPipeline
    participant Cache as cache/parsed/{doc_hash}.json
    participant Parser as DocumentParser (Docling / pypdf)
    participant Vision as VLMVisionCaptioner (Jina OCR/VLM)
    participant Embed as JinaEmbedder (/v1/embeddings)
    participant Qdrant as QdrantVectorStore

    Client->>Pipe: ingest_file(file_path, force_reindex)
    Pipe->>Pipe: doc_hash = compute_file_sha256(file_path)
    Pipe->>Qdrant: has_doc_hash(doc_hash)
    alt Not force_reindex and already indexed
        Qdrant-->>Pipe: True
        Pipe-->>Client: status = "skipped_duplicate"
    else New file or force_reindex=True
        Pipe->>Parser: parse_document(file_path)
        Parser->>Cache: Check hash + settings signature
        alt Cache hit
            Cache-->>Parser: Return raw parsed blocks
        else Cache miss
            Parser->>Parser: Image -> VLM, else Docling primary (pypdf/text fallback)
            loop Each PDF page with < 20 non-whitespace chars (if ENABLE_PER_PAGE_OCR)
                Parser->>Parser: Render single page PNG via pypdfium2 (skip blank pages)
                Parser->>Vision: ocr_page(png_bytes) via jina-ocr-v1
                Vision-->>Parser: Markdown page transcription
            end
            Parser->>Cache: Atomic write (.tmp -> os.replace)
        end
        Parser->>Parser: Merge by section_path, split <= 650 tokens (overlap 80), assign {doc_hash}_{page_range}_{idx:04d}
        Parser-->>Pipe: List[DocumentChunk]
        Pipe->>Embed: embed_batch(texts, is_query=False) in batches <= 64
        Embed-->>Pipe: 1024-dim normalized float vectors
        Pipe->>Qdrant: upsert_chunks(chunks, vectors)
        opt force_reindex=True
            Pipe->>Qdrant: delete_by_doc_hash(doc_hash, exclude_chunk_ids=new_ids)
        end
        Pipe-->>Client: status = "indexed"
    end
```

### Detailed Ingestion Steps

1. **SHA-256 Deduplication ([`src/ingestion/pipeline.py`](src/ingestion/pipeline.py), [`src/ingestion/parser.py`](src/ingestion/parser.py)):**
   - Computes file SHA-256 in 64 KB chunks (`compute_file_sha256`).
   - If `force_reindex=False` and `vector_store.has_doc_hash(doc_hash)` is true, exits early with `status="skipped_duplicate"`.

2. **Parse Cache Lookup ([`src/ingestion/parser.py`](src/ingestion/parser.py)):**
   - Checks `cache/parsed/{doc_hash}.json` (`ENABLE_PARSE_CACHE=True`).
   - Validates `_PARSE_CACHE_VERSION == 1`, `doc_hash`, and settings signature (`do_table_structure`, `generate_picture_images`, `enable_per_page_ocr`, `vision_provider`).
   - Stores **pre-chunk raw blocks** (`page_numbers`, `section_path`, `content_type`, `text`) so chunking parameters (`CHUNK_MAX_TOKENS`, `CHUNK_OVERLAP_TOKENS`) can be tuned later without re-running Docling or paying for `jina-ocr-v1` again.

3. **Single-Parser Extraction Strategy ([`src/ingestion/parser.py`](src/ingestion/parser.py)):**
   - **Standalone Images** (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`): Sent directly to `VLMVisionCaptioner.describe_figure()` (`jina-vlm`, falling back to `jina-ocr-v1` if needed) using `DEFAULT_CHART_PROMPT`.
   - **Primary Parser (Documents):** Runs IBM Docling `DocumentConverter` with `do_ocr=False`, `do_table_structure` (`False` default), `force_backend_text=True`, `generate_page_images=False`, `generate_picture_images` (`False` default), followed by `HierarchicalChunker`. Preserves real provenance `page_numbers`, heading breadcrumbs (`section_path = " > ".join(headings)`), and `content_type` (`"table"` vs `"text"`).
   - **Strict Fallback Parser:** Invoked **only** if Docling fails for a file (never mixed with Docling on the same file). Uses `pypdf.PdfReader` page-by-page for `.pdf`, or `_split_markdown_by_headings()` for plain text/Markdown.

4. **Per-Page OCR & Optional Figure Extraction ([`src/ingestion/parser.py`](src/ingestion/parser.py), [`src/ingestion/vision.py`](src/ingestion/vision.py)):**
   - Tracks extracted non-whitespace character count per PDF page (`_MIN_TEXT_LAYER_CHARS = 20`).
   - Only pages with `< 20` characters trigger `_render_pdf_page_png(file_path, page_no)` using `pypdfium2` (`scale=2.0`).
   - Blank uniform-color pages (`extrema[0] == extrema[1]`) are skipped; non-blank pages are transcribed via `VLMVisionCaptioner.ocr_page()` (`POST https://api.jina.ai/v1/chat/completions`, `model="jina-ocr-v1"`, `max_completion_tokens=4096`, 3-attempt retry on `429`/`500`/`502`/`503`/`504` and transport errors).
   - OCR blocks are stably sorted back into ascending `page_numbers` order.
   - If `GENERATE_PICTURE_IMAGES=True`, cropped `doc.pictures` are sent to `describe_figure()` and stored with `content_type="diagram_vlm"`.

5. **Heading-First, Token-Bounded Chunking & Deterministic IDs ([`src/ingestion/parser.py`](src/ingestion/parser.py)):**
   - Token counting uses `tiktoken` (`cl100k_base`) when installed, otherwise a deterministic regex token estimator (`round(len(units) * 1.15)`).
   - **Heading Merge:** Consecutive `"text"` blocks sharing the exact same `section_path` merge up to `CHUNK_MAX_TOKENS` (`650`); `"table"` and `"diagram_vlm"` blocks never merge into text.
   - **Token Split:** Oversized sections split hierarchically via `split_text_into_token_chunks()` (`paragraphs` → `lines` → `sentences` → `token slices`) strictly capped at `650` tokens with `CHUNK_OVERLAP_TOKENS = 80`.
   - **Deterministic Chunk IDs:** Built as `"{doc_hash}_{page_range}_{chunk_counter:04d}"` where `page_range` is `p{n}` (single page), `p{start}-{end}` (multi-page), or `p0` (non-paged formats like `.md`/`.txt` — avoiding fabricated page-1 citations).

6. **Dense Vector Embedding ([`src/ingestion/embeddings.py`](src/ingestion/embeddings.py)):**
   - `JinaEmbedder.embed_batch(texts, is_query=False)` uses a pooled `httpx.Client` to call `POST https://api.jina.ai/v1/embeddings` in batches of `64`.
   - Payload for `jina-embeddings-v5-text-small`: `task="retrieval.passage"`, `dimensions=1024`, `normalized=True`, `truncate=True`, `embedding_type="float"`.
   - Sorts response `data` items by `index`, verifies exact count, `1024`-dim length, and `math.isfinite()` on every coordinate. Fails fast with `ValueError`/`RuntimeError` if `JINA_API_KEY` is missing or requests fail (no mock embeddings).

7. **Qdrant Storage & Safe Re-Indexing ([`src/storage/vector_store.py`](src/storage/vector_store.py)):**
   - Maps each `chunk.id` deterministically to a UUIDv5 (`uuid.uuid5(uuid.NAMESPACE_DNS, chunk.id)`), promotes filterable payload keys (`doc_hash`, `chunk_id`, `source_file`, `page_numbers`, `section_path`, `content_type`), and upserts with `wait=True`.
   - When `force_reindex=True`, `IngestionPipeline` upserts the new chunks first, then calls `delete_by_doc_hash(doc_hash, exclude_chunk_ids=...)` so stale trailing chunks from an older parse are removed without leaving an empty gap if embedding fails mid-run.

---

## 5. Query Execution & LangGraph Reasoning State Machine

Queries run through `build_rag_graph()` / `get_rag_graph()` in [`src/agent/graph.py`](src/agent/graph.py) using `RAGState` (`src/agent/state.py`):
`question`, `chat_history`, `retrieved_chunks`, `confidence_score`, `rewritten_question`, `rerank_scores`, `intent`, `answer`, `retry_count`, `stream_answer`.

```mermaid
flowchart TD
    Start(["User Question"]) --> Triage["00 // triage_node (LLM JSON intent)"]
    Triage -->|"intent == 'direct'"| Direct["direct_generate_node (confidence = 1.0)"]
    Direct --> Done(["END"])

    Triage -->|"intent == 'retrieval' (default)"| Retrieve["01 // retrieve_node (Jina retrieval.query + Qdrant Top-15)"]
    Retrieve --> Rerank["01.5 // rerank_node (Jina Reranker v3.5 -> Top-5)"]
    Rerank --> Grade["02 // grade_node (LLM JSON 0.00 - 1.00)"]

    Grade --> Gate{"confidence >= 0.70?"}
    Gate -->|"Yes"| Gen["03 // generate_node (Answer + citations)"]
    Gate -->|"No and retry_count < 2"| Rewrite["rewrite_node (retry_count += 1)"]
    Rewrite --> Retrieve
    Gate -->|"No and retry_count >= 2"| Refuse["03 // generate_node (FALLBACK_REFUSAL_TEMPLATE)"]

    Gen --> Done
    Refuse --> Done
```

### Step-by-Step Query Execution Flow

1. **Node 00 — `triage_node` ([`src/agent/nodes.py`](src/agent/nodes.py), [`src/agent/prompts.py`](src/agent/prompts.py)):**
   - Calls `LLMClient.generate(json_mode=True)` with `TRIAGE_SYSTEM_PROMPT`.
   - Routes `"direct"` only for greetings, small talk, or ANRI capability questions; defaults to `"retrieval"` for domain/technical queries or malformed JSON output, while propagating `LLMError` immediately on provider/configuration failures.
   - `decide_intent_route()` routes `"direct"` → `direct_generate_node` (sets `confidence_score=1.0`, `retrieved_chunks=[]`, skips Qdrant/reranker) or `"retrieval"` → `retrieve_node`.

2. **Node 01 — `retrieve_node` ([`src/agent/nodes.py`](src/agent/nodes.py)):**
   - Resolves `active_query = state.get("rewritten_question") or state.get("question")`.
   - Calls `JinaEmbedder.embed_text(active_query, is_query=True)` (`task="retrieval.query"`).
   - Queries `QdrantVectorStore.search(query_vector, top_k=fetch_limit)` where `fetch_limit = RERANK_CANDIDATES_K` (`15`) if `USE_RERANKER=True`, else `RETRIEVAL_TOP_K` (`5`).

3. **Node 01.5 — `rerank_node` ([`src/agent/nodes.py`](src/agent/nodes.py), [`src/agent/reranker.py`](src/agent/reranker.py)):**
   - If `USE_RERANKER=True`, calls `JinaReranker.rerank(query, chunks, top_n=5)` against `POST https://api.jina.ai/v1/rerank` (`model="jina-reranker-v3.5"`, `return_documents=False`, batched `<=64` candidates per call).
   - Validates returned `index` bounds, non-duplication, and finite `relevance_score` before writing `chunk.metadata["rerank_score"] = round(score, 4)`, sorts descending, and trims to top `5`.
   - On reranker API error, `rerank_node` catches the exception and safely falls back to the top `5` Qdrant dense-score candidates.

4. **Node 02 — `grade_node` & `decide_next_step` ([`src/agent/nodes.py`](src/agent/nodes.py), [`src/agent/graph.py`](src/agent/graph.py)):**
   - Returns `confidence_score = 0.0` immediately if `retrieved_chunks` is empty.
   - Otherwise serializes retrieved chunks into a JSON array via `format_chunk_context()` (`chunk_id`, `source_file`, `page_numbers`, `section_path`, `content_type`, `text`) so untrusted chunk contents remain isolated from system instructions.
   - Calls `LLMClient.generate(json_mode=True)` with `GRADE_SYSTEM_PROMPT` (evidence-sufficiency rubric: `0.00`, `0.25`, `0.50`, `0.75`, `1.00`) and clamps `confidence_score` to `[0.0, 1.0]`.
   - `decide_next_step()` routes:
     - `confidence >= CONFIDENCE_THRESHOLD` (`0.70`) → `generate_node`
     - `confidence < 0.70` and `retry_count < 2` → `rewrite_node`
     - `retry_count >= 2` → `generate_node` (refusal path)

5. **Self-Correction — `rewrite_node` ([`src/agent/nodes.py`](src/agent/nodes.py)):**
   - Increments `retry_count` (`1`, max `2`) and uses `REWRITE_SYSTEM_PROMPT` to produce one concise search query preserving exact symbols, API names, compiler errors, versions, and numbers.
   - Updates `rewritten_question` and loops back to `retrieve_node` → `rerank_node` → `grade_node`.

6. **Node 03 — `generate_node` ([`src/agent/nodes.py`](src/agent/nodes.py), [`src/agent/llm.py`](src/agent/llm.py)):**
   - **Refusal Path:** If `confidence < 0.70` and `retry_count >= 2`, returns `FALLBACK_REFUSAL_TEMPLATE` displaying `confidence_score` and `threshold`.
   - **Answer Synthesis Path:** Formats chunks via `format_chunk_context()` and invokes `LLMClient` (`GENERATE_SYSTEM_PROMPT` enforcing `[Source: <filename>, Page <number>]` or `[Source: <filename>, Section: <section_path>]` citations without inventing metadata).
   - **Streaming:** When `stream_answer=True`, `_generate_answer()` iterates `client.stream(...)` (Groq or Gemini SSE) and emits `{"type": "answer_token", "token": token}` into LangGraph's `get_stream_writer()`.

---

## 6. LLM Client, API Resilience & Failure Behavior

| Component | Endpoint / Transport | Retry / Timeout | Missing Key or Error Behavior |
| :--- | :--- | :--- | :--- |
| **`JinaEmbedder`** | `POST api.jina.ai/v1/embeddings` (pooled `httpx.Client`) | `45s` timeout; 3 attempts on `429`/`5xx`/transport errors | Raises `ValueError` / `RuntimeError` immediately (no mock vectors) |
| **`JinaReranker`** | `POST api.jina.ai/v1/rerank` (pooled `httpx.Client`) | `45s` timeout; 3 attempts on `429`/`5xx`/transport errors | Raises unless `ALLOW_MOCK_FALLBACK=True`; `rerank_node` falls back to top-K dense results |
| **`VLMVisionCaptioner`** | `POST api.jina.ai/v1/chat/completions` (`jina-ocr-v1`, `jina-vlm`) | `45s` timeout; 3 attempts on `429`/`5xx`/transport errors | Raises unless `ALLOW_MOCK_FALLBACK=True`; per-page OCR loop logs page failure & continues |
| **`LLMClient`** | Groq (`api.groq.com/openai/v1/chat/completions`) or Gemini (`generativelanguage.googleapis.com`) (pooled `httpx.Client`) | `45s` timeout; 3 attempts on `429`/`5xx`/transport errors (`Retry-After` capped at `5s`); Gemini cascades across model names strictly on `404` | Fails loudly with `LLMConfigurationError` (missing key/invalid provider) or `LLMProviderError` (no mock fallback; never retries mid-stream after tokens emit) |
| **`QdrantVectorStore`** | Local disk (`qdrant_data`) or Qdrant Cloud (`QDRANT_URL`) | Thread-safe singleton (`threading.RLock`) | Raises `ValueError` on collection vector-dimension mismatch |

---

## 7. REST API & Observability Dashboard

FastAPI ([`src/dashboard/server.py`](src/dashboard/server.py)) mounts static SPA assets ([`index.html`](src/dashboard/static/index.html), [`style.css`](src/dashboard/static/style.css), [`app.js`](src/dashboard/static/app.js)) at `/` and serves REST/SSE endpoints backed by [`IngestionJobManager`](src/dashboard/jobs.py):

| Method & Route | Purpose | Key Behavior |
| :--- | :--- | :--- |
| `GET /health` | Liveness probe | Lightweight readiness check returning app status and version without querying Qdrant or disk. |
| `GET /api/stats` | System telemetry ribbon | Queries Qdrant `points_count` (thread-safe), counts `data/` files, returns active `embedding_model`, `reranker_model`, `vision_model`, `llm_model`, `chunk_max_tokens`, and `[API]` device tags. |
| `GET /api/documents` | Cryptographic document ledger | Scans `data/`, computes SHA-256 per file, checks `vector_store.has_doc_hash(doc_hash)`, and attaches active/latest `ingest_job` telemetry. |
| `POST /api/upload` | Non-blocking upload + queue | Streams upload to a hidden temp file + SHA-256 in the threadpool, checks active path conflicts (`409` or deduplicated `202`), promotes into `data/`, and queues `IngestionPipeline.ingest_file` (`202 Accepted`) when `auto_ingest=true`. |
| `POST /api/ingest` | Index / re-index file in `data/` | Queues `IngestionPipeline.ingest_file(..., force_reindex=payload.force_reindex)` onto `IngestionJobManager` (`202 Accepted`; optional `?wait=true` blocks until completion). |
| `GET /api/ingest/jobs` | Background job list | Returns active and recent ingestion jobs (`?active_only=true` supported) for lightweight UI polling. |
| `GET /api/ingest/jobs/{job_id}` | Single job status | Returns live stage (`deduplicating`/`parsing`/`embedding`/`upserting`), chunk count, and error details for one job. |
| `POST /api/query` | Synchronous query execution | Collects final `trace` JSON via `_collect_query_trace()` (non-streaming); rejects blank questions (`400`) and maps `LLMConfigurationError` (`503`), `429` (`429`), and other `LLMProviderError` (`502`). |
| `POST /api/query/stream` | Streaming query execution | Streams LangGraph `updates` + `custom` modes over SSE (`data: {"event": "token", ...}`, ending with `{"event": "complete", "trace": ...}` or structured `{"event": "error", "detail": ..., "partial": ...}`). |

**Dashboard SPA ([`src/dashboard/static/app.js`](src/dashboard/static/app.js)):**
- Polls `/api/stats` and `/api/documents` on load/refresh/ingest.
- Consumes `/api/query/stream` via `ReadableStream`, renders incremental answer tokens paced via `requestAnimationFrame`, then replaces with formatted citation pills (`renderAnswerText`), lights up circuit nodes (`00 // TRIAGE`, `01 // RETRIEVE`, `01.5 // RERANK`, `02 // GRADE`, `03 // GENERATE`, `REWRITE LOOP`), sets the confidence gauge, and populates the chunk inspection drawer (`score`, `rerank_score`, `source_file`, `page_numbers`, chunk text).

---

## 8. Configuration & Storage Layout

### Active Workspace Directories
- `data/` — Raw uploaded/source documents (git-ignored).
- `cache/parsed/` — SHA-256 keyed JSON parse cache `{doc_hash}.json` (git-ignored).
- `qdrant_data/` — Default local Qdrant disk database when `QDRANT_URL` is unset (git-ignored).

### Key Settings ([`src/config.py`](src/config.py) & [`.env.example`](.env.example))
- **Providers & Keys:** `LLM_PROVIDER` (`"groq"`), `GROQ_API_KEY`, `GROQ_MODEL` (`"qwen/qwen3.8-27b"`), `GEMINI_API_KEY`, `GEMINI_MODEL` (`"gemini-3.6-flash"`), `JINA_API_KEY`, `JINA_API_BASE_URL` (`"https://api.jina.ai/v1"`).
- **Jina Models & Retrieval:** `EMBEDDING_PROVIDER` (`"jina"`), `JINA_EMBEDDING_MODEL` (`"jina-embeddings-v5-text-small"`), `JINA_EMBEDDING_DIM` (`1024`), `USE_RERANKER` (`true`), `RERANKER_PROVIDER` (`"jina"`), `JINA_RERANKER_MODEL` (`"jina-reranker-v3.5"`), `RERANK_CANDIDATES_K` (`15`), `RETRIEVAL_TOP_K` (`5`), `CONFIDENCE_THRESHOLD` (`0.70`).
- **Parsing, OCR & Chunking:** `VISION_PROVIDER` (`"jina"`), `JINA_OCR_MODEL` (`"jina-ocr-v1"`), `JINA_VLM_MODEL` (`"jina-vlm"`), `ENABLE_PER_PAGE_OCR` (`true`), `DO_OCR` (`false` in Docling), `DO_TABLE_STRUCTURE` (`false`), `GENERATE_PICTURE_IMAGES` (`false`), `CHUNK_MAX_TOKENS` (`650`), `CHUNK_OVERLAP_TOKENS` (`80`), `ENABLE_PARSE_CACHE` (`true`), `ALLOW_MOCK_FALLBACK` (`false`).

---

## 9. Current Design Boundaries (Code-Verified)

1. **Dense-Only Vector Search:** Retrieval currently uses dense Cosine similarity only; sparse/BM25 hybrid search + RRF is not implemented in `QdrantVectorStore`.
2. **Aggregate Context Grading:** `grade_node` scores all top-5 chunks as a single JSON array rather than producing per-chunk evidence grades.
3. **Fail-Loud Embeddings & LLM vs. Optional Retrieval/Vision Fallback:** `LLMClient`, `JinaEmbedder`, and `GeminiEmbedder` always fail loudly without mock fallbacks (`LLMConfigurationError` / `LLMProviderError` / `ValueError`), while `ALLOW_MOCK_FALLBACK` (default `false`) remains scoped solely to `JinaReranker` and `VLMVisionCaptioner` for optional offline testing.
4. **In-Process Job Queue & Open Localhost Security:** `/api/upload` and `/api/ingest` execute via an in-process single-worker `IngestionJobManager` (ephemeral across server restarts; files remain in `data/`), and FastAPI enables `allow_origins=["*"]` with no API authentication (intended for local workstation use unless hardened before remote exposure).
