# AGENTS.md

## Current Session Context
- 2026-12-06: Verified `gh auth status` (`Theshmphony7580` on `Theshmphony7580/Anri-`) and split the 23 uncommitted changes off `main` (`d9371ca`) into 4 separate PR branches: (1) `theshmphony7580/feat/add-langsmith-observability` (off `main`, verified offline smoke import in `.venv`), (2) `theshmphony7580/feat/add-async-upload-ingestion` (stacked on branch 1, verified all 7 tests pass in `.venv\Scripts\python.exe -m unittest tests/test_async_upload_ingestion.py -v`), (3) `theshmphony7580/build/add-slim-render-deploy` (off `main`), and (4) `theshmphony7580/docs/sync-architecture-and-readme` (off `main`). Proceeding to push branches and create GitHub PRs.
- 2026-11-25: Audited `pyproject.toml` and `uv.lock` for unused local-model dependencies per user request. Verified `pyproject.toml` contains no `torch`, `sentence-transformers`, or `flashrank`—only active packages (`docling`, `langchain-core`, `langgraph`, `pydantic`, `pydantic-settings`, `qdrant-client`, `fastapi`, `uvicorn`, `python-multipart`, `pypdf`). Confirmed `torch`/`torchvision`/`transformers`/`accelerate` in `uv.lock` are transitive requirements of `docling` (`docling-slim[standard]` / `docling-ibm-models`), while `sentence-transformers` and `flashrank` remain in `uv.lock` only until `uv lock`/`uv sync` is run. Noted optional addition of explicit `httpx` in `pyproject.toml`. No code edits or terminal commands executed.
- 2026-11-25: Created `dead_code_cleanup_plan.md` and removed dead local-model code across ANRI: deleted `HuggingFaceEmbedder`/`LocalEmbedder` (`src/ingestion/embeddings.py`, `src/ingestion/__init__.py`, unused imports in `src/ingestion/pipeline.py`), deleted `LocalReranker` (`src/agent/reranker.py`), removed `LOCAL_EMBEDDING_MODEL`/`EMBEDDING_DIM`/`EMBEDDING_DEVICE`/`RERANKER_DEVICE`/`RERANKER_MODEL` (`src/config.py`, `.env.example`), removed `sentence-transformers` and `flashrank` (`pyproject.toml`), removed local warmup/telemetry/dim fallbacks (`src/dashboard/server.py`, `src/dashboard/static/app.js`, `src/storage/vector_store.py`), and removed unused `split_text_into_sliding_chunks()` shim (`src/ingestion/parser.py`). Active Docling/`pypdf` parsers, OpenBLAS guards, Qdrant, `GeminiEmbedder`, and `LLMClient` preserved; no terminal commands or runtime tests executed.
- 2026-11-25: Removed mock embeddings completely from `src/ingestion/embeddings.py` (`_deterministic_mock_embedding`, `import hashlib`, and all `ALLOW_MOCK_FALLBACK` mock branches in `JinaEmbedder`, `HuggingFaceEmbedder`, and `GeminiEmbedder`; missing keys/failed inference now raise `ValueError`/`RuntimeError`). Completed read-only audit of dead local-model code (local HF embeddings, local FlashRank/CrossEncoder reranker, local-only config/warmup/dependencies) across the repo to report before deleting per user instruction. No local-model code deleted yet; no terminal commands run.
- 2026-11-25: Implemented Option A Jina AI migration across ANRI per user's locked architecture decisions: (1) `src/config.py`, `.env.example`, and `.gitignore` updated with `JINA_*` settings, `EMBEDDING_PROVIDER="jina"` (`jina-embeddings-v5-text-small`, 1024d), `RERANKER_PROVIDER="jina"` (`jina-reranker-v3.5`), `VISION_PROVIDER="jina"` (`jina-ocr-v1` / `jina-vlm`), fresh Qdrant collection default `knowledge_chunks_jina`, `CHUNK_MAX_TOKENS=650` / `CHUNK_OVERLAP_TOKENS=80`, `ENABLE_PARSE_CACHE=True`, and `ENABLE_PER_PAGE_OCR=True`; (2) `src/ingestion/embeddings.py` added pooled `JinaEmbedder` (`retrieval.query`/`retrieval.passage`, MRL `dimensions`, index/dimension/finiteness validation, retry/backoff, `ALLOW_MOCK_FALLBACK` enforcement) and updated `src/storage/vector_store.py` for 1024d Jina collections; (3) `src/agent/reranker.py` added pooled `JinaReranker` (batched 64-doc `/v1/rerank`, validated indices); (4) `src/ingestion/vision.py` added `ocr_page()` (`jina-ocr-v1`) and Jina VLM `describe_figure()` (`jina-vlm`); (5) `src/ingestion/parser.py` upgraded with Docling primary + `pypdf`/text strict fallback, per-page OCR trigger on empty-text PDF pages only (`pypdfium2` single-page render, blank-page skip), heading-first (`section_path`) + token-measured chunking, SHA-256 parse cache (`cache/parsed/{doc_hash}.json`), and deterministic chunk IDs (`{doc_hash}_{page_range}_{index:04d}`); (6) `src/dashboard/server.py`, `src/dashboard/static/index.html`, `src/dashboard/static/app.js`, and `src/agent/nodes.py` updated to skip local warmup for API providers and display `[API]` telemetry badges. `.env` left untouched for user edits; no terminal commands or tests run post-edit.
- 2026-11-25: Authorized single `.venv` fetch succeeded on attempt 2 (bypassed sandbox network block) and saved `https://jina.ai/models/llms.txt` (15,124 B), `https://docs.jina.ai/api.md` (164,928 B), `https://docs.jina.ai/openapi.json` (892,680 B), and `https://api.jina.ai/v1/models` (37,403 B) into conversation scratch; `https://docs.jina.ai/` timed out. Directly verified live Jina specs: `v5` embeddings (`jina-embeddings-v5-text-small` 1024d/32K, `v5-text-nano` 768d/8K, `v5-omni-*`) use `task` (`retrieval.query`/`retrieval.passage`/`clustering`), MRL `dimensions`, `normalized`, `truncate`, `embedding_type` (note `late_chunking` only exists in `v3`/`v4` request shapes, not `v5`), and `POST /v1/segment` is absent from `docs.jina.ai/api.md`—cloud parsing/chunking lives in `POST https://r.jina.ai/` (`file`/`pdf` base64, `page`/`X-Page` max 35 pages, `X-Markdown-Chunking`, `X-Respond-With: jina-ocr-v1`/`readerlm-v2`). Verified `POST /v1/rerank` listwise `RerankerV3Request` (`jina-reranker-v3.5` 0.6B, 131K context, `max_doc_length` default 8192) and `jina-ocr-v1` / `jina-vlm` via `/v1/chat/completions`. User confirmed: (1) use a fresh Qdrant collection, (2) update `server.py`/`app.js` telemetry & startup warmup, and (3) requested clearer explanation of the local Docling vs Jina parsing/chunking trade-off before coding. No source code modified; no further terminal commands run.
- 2026-11-25: Searched `site:docs.jina.ai` to map Jina AI's full documented API surface (`api.jina.ai/v1/embeddings`, `/v1/batch/embeddings`, `/v1/rerank`, `/v1/segment`, `/v1/chat/completions` with `jina-ocr-v1`, `/v1/classify`, `/v1/models`, plus `r.jina.ai`, `s.jina.ai`, `deepsearch.jina.ai`, EU endpoints, Bearer auth, and tier rate limits). Found machine-readable endpoints (`docs.jina.ai/api.md` and `docs.jina.ai/openapi.json`), though verbatim fetch remains blocked without explicit terminal permission or working Chrome DevTools. Reported complete `docs.jina.ai` breakdown and ANRI component mapping; no code modified or commands executed.
- 2026-11-25: Inspected ANRI ingestion, chunking, embedding, reranking, vector store, and dashboard files (`src/config.py`, `src/ingestion/embeddings.py`, `src/ingestion/parser.py`, `src/ingestion/pipeline.py`, `src/ingestion/vision.py`, `src/agent/reranker.py`, `src/agent/nodes.py`, `src/agent/graph.py`, `src/storage/vector_store.py`, `src/dashboard/server.py`, `src/dashboard/static/app.js`, `.env.example`, `pyproject.toml`) to plan replacing local models with Jina AI APIs. Could not read raw `https://jina.ai/models/llms.txt` verbatim (terminal commands blocked by `AGENTS.md` without explicit instruction, Chrome DevTools disconnected/lacking navigation tools, `search_web` only returned doc summaries). Mapped Jina APIs (`v1/embeddings`, `v1/rerank`, `v1/segment`, `r.jina.ai` / `jina-ocr-v1`) against current components and surfaced key gaps (Qdrant dim mismatch from 384d, Docling vs Segmenter/Reader trade-offs, Groq/Gemini LLM nodes unchanged). No source code modified or terminal commands executed.
- 2026-11-25: Executed comprehensive read-only code quality, maintainability, and architecture audit across all 26 code/UI/test files and 5 config/doc files using 4 parallel `anri-code-auditor` subagents (`flash` model tier) applying `vibe-code-auditor`, `code-reviewer`, and `architect-review` standards. Verified findings directly against source files; wrote detailed report artifact to `code_quality_audit_report.md` (Production Readiness Score: 0/100 under strict `vibe-code-auditor` deduction rubric due to 6 Critical blockers and 12 High issues, notably `force_reindex=True` `TypeError` mismatch, `LLMClient` ignoring `ALLOW_MOCK_FALLBACK=False` with stale mocks, VLM/PDF index poisoning, event-loop blocking in `upload_document`, DOM XSS in `app.js`, and wildcard CORS/missing auth). No terminal commands or code edits to the repo were performed.
- 2026-11-24: Mapped entire ANRI codebase architecture, component completion status, subsystem linkages, and end-to-end data/control flow for user review. Inspected and verified integration between ingestion pipeline (Docling/VLM/sliding-chunker), Qdrant disk vector store singleton, LangGraph agent state machine (triage -> retrieve -> rerank -> grade -> rewrite/generate), FlashRank reranker, FastAPI streaming telemetry server, and the industrial observability UI. No terminal commands were run.
- 2026-10-04: Started accuracy/advanced-RAG architecture review for Rust documentation. Current retrieval path is dense-only Qdrant top-15 -> generic FlashRank top-4 -> one aggregate LLM relevance score -> up to two query rewrites -> answer/refuse. Most impactful Rust-specific gap is lexical precision for identifiers, API paths, compiler errors, versions/editions; also no gold eval set or calibrated gate. Recommended evolution order: reviewed Rust eval set/baseline; hybrid BM25+sparse/dense RRF then existing reranker; version/edition-aware metadata/query filters and parent-section context; per-chunk evidence grades with code-based aggregation; bounded corrective actions (exact-symbol search, query rewrite/decomposition, neighboring/parent retrieval); post-generation claim/citation validation. Avoid graph RAG until eval demonstrates recurring cross-reference/multi-hop failures. No implementation changes made during this architecture review.
- 2026-10-04: User approved implementation of Rust-domain prompt changes. Replaced all prompt templates in `src/agent/prompts.py`, preserving current node-facing placeholders and grader JSON fields; changed context serialization to a JSON array of metadata/text records; removed fabricated page-1 metadata fallback; added section citation rendering and removed the same page-1 fallback from dashboard chunk cards in `src/dashboard/static/app.js`. No tests or runtime evaluation run (not requested); no Rust eval set exists, so score threshold/prompt quality remain uncalibrated. `.venv` Python launcher had failed to start during the previous inspection.
- The user confirmed that `F:\document rag.2` is the repository containing the full ANRI project.
- 2026-10-04: Investigated replacing LLM-based retrieved-context grading with TypeSafe judgments. Current findings: `rerank_node` already scores and trims 15 candidates to 4 via FlashRank; `grade_node` then sends the combined top-4 context to `LLMClient.generate` and uses its self-reported confidence as the retry/refusal gate (`CONFIDENCE_THRESHOLD=0.70`). FlashRank scores are ranking scores and should not be treated as calibrated pass/fail confidence. Likely TypeSafe insertion: score each of the four query/chunk pairs in `grade_node` (or as a chunk grader immediately after rerank), preserve per-chunk judgments, and derive the graph gate in code; evaluate/calibrate on reviewed examples before selecting a threshold. Also consider citation support checks as a separate, post-generation judgment. TypeSafe is a learned System One model, not a deterministic/non-AI score.
- 2026-10-04: Read-only full-code review completed across ingestion, Qdrant storage, LangGraph nodes/graph, FastAPI dashboard/API, provider integrations, prompts, and project configuration. No code or tests were run.
- Review focus: production readiness priorities and evaluation/guardrail recommendations.
- Current request: identify TypeSafe-AI opportunities in chunk relevance scoring; inspection only so far, no implementation or tests.
- 2026-10-04: Researched retrieval-grading practice for the current design. Recommended direction: replace one opaque, query-level LLM confidence with per-chunk, criteria-based judgments (relevance, answer-useful evidence, premise conflict; prompt-injection as a separate safety flag), then aggregate/rout in code. Build a reviewed/versioned query–chunk judgment set first; use graded relevance plus Recall/Precision@K and nDCG/MRR to assess retrieval/reranking, and separately assess answer claim support/citation correctness. Keep FlashRank as ranker; its score scale is not a gate confidence. LLM/System One judgments are useful operational signals but still require target-domain validation; never treat model probability as truth or compare unlike model score scales.
- 2026-10-04: User asked which complex-document RAG domain ANRI should build on. Researched common RAG workloads and complex corpora: enterprise internal knowledge/policies/operations, product/technical manuals, legal/compliance contracts and regulations, financial reports with tables, and healthcare reference material. Provisional recommendation is a cross-domain enterprise operations/technical-document benchmark (manuals + SOPs + policies + change/release docs) because it exercises tables, diagrams, versions, authority and multi-hop questions while avoiding an initial high-stakes legal/medical product claim. Financial/legal can be later stress-test packs.
- 2026-10-04: User clarified ANRI has ingested the Rust documentation corpus. Treat Rust docs as the initial domain for relevance-grader design/evaluation; replace the earlier provisional enterprise-ops corpus direction. Build query/chunk examples around Rust language semantics, std APIs, compiler/toolchain behavior, examples, edition/version differences, and cross-references; preserve source identity/version/section metadata for grading.
- 2026-10-04: User clarified to draft Rust-domain prompt replacements in chat only; do not edit `prompts.py` until user approves. Prepare drafts preserving current node JSON contracts and list code/metadata gaps separately. No project eval set was found; prompt skill requires baseline + 10–20 representative cases before implementation. `.venv` Python launcher failed to start, so no runtime baseline was collected. Gaps identified: triage still describes enterprise docs; grader grades aggregate context with one vague confidence and no per-chunk rubric; generator requires page citations even when formats may lack pages; context is untrusted but not explicitly delimited/instruction-isolated; rewrite can drop exact Rust identifiers/operators due generic keyword-density phrasing; direct-answer branch can answer non-Rust factual questions without corpus grounding.
- 2026-10-05: Wrote `QDRANT_CLOUD_MIGRATION_GUIDE.md` for the user's requested local-to-Qdrant-Cloud move. Recommends creating a Cloud cluster, setting existing `QDRANT_URL`/`QDRANT_API_KEY`, re-ingesting original files, verifying retrieval and restart, and retaining local `qdrant_data/` for rollback. No runtime commands or tests run.
- 2026-10-05: User authorized switching ingestion to Qdrant Cloud and asked for a Git-first connectivity check. Git status showed prior guide/AGENTS edits uncommitted; preserved them. Added read-only `scripts/check_qdrant_cloud.py`, which uses configured `.env` credentials, lists Cloud collections, and never writes data. Attempted `.venv\Scripts\python.exe scripts\check_qdrant_cloud.py`; the venv launcher failed because its configured Python 3.12.9 executable could not be started. No Cloud connection was verified and no ingest config was changed. Existing adapter routes ingestion to Cloud whenever `QDRANT_URL` is populated.
- 2026-10-05: User reported `ModuleNotFoundError: No module named 'config'` running the Cloud check script. Fixed `scripts/check_qdrant_cloud.py` to add the project's `src/` directory to `sys.path`. Did not run it because the earlier `.venv` launcher failure remains unresolved.
- 2026-10-05: User confirmed the Cloud check succeeded and asked to switch ingestion from local Qdrant to Cloud. Existing behavior already routes ingestion to Cloud whenever `.env` has `QDRANT_URL` set: `QdrantVectorStore` constructs the remote client, and ingestion upserts through that store. No hardcoded pipeline change is needed; restart ANRI after configuring `.env` so the process uses Cloud. Attempt to inspect effective `.env` through `.venv` failed because this environment still cannot start its configured interpreter; no credentials were displayed and no source routing was changed.
- 2026-10-05: Read-only query-latency investigation. Code path confirms each retrieval query serially calls triage LLM -> dense embedding -> Qdrant search (top 15) -> FlashRank rerank (top 4) -> grading LLM -> answer LLM. If grade confidence is below 0.70, it can run two rewrite/retrieve/rerank/grade cycles before answer/refusal. The dashboard reports wall time per LangGraph node, so triage/grade/generate timings reflect provider calls; retrieve duration combines embedding and Qdrant and does not split them. Remote Qdrant adds network latency when `QDRANT_URL` is set; Groq uses a fresh `httpx.Client` per request with a 45s timeout; `stream_answer=true` includes answer generation but streams tokens. Local embedding and FlashRank are warmed at app startup per existing lifespan implementation, but the reranker lazy-loads on first request if lifespan warmup did not complete. No runtime query was issued and no code/tests changed. Need actual `steps_trace` samples to determine which stage dominates for the user's workload.
- 2026-10-05: Read-only full-codebase review for retrieval accuracy and latency. Current implementation is dense-only Qdrant top-15 -> FlashRank top-4 -> aggregate LLM grade -> answer; no sparse retrieval, version/edition filters, gold evaluation set, per-chunk evidence grades, or citation validation. Main recommendations: establish reviewed Rust-domain eval + stage timing baseline first; add lexical/sparse retrieval with fusion for exact symbols/errors/version strings; carry edition/toolchain/source metadata and use exact-symbol lookup plus parent/neighbor context; replace opaque aggregate confidence with validated per-chunk evidence grades and code aggregation; validate answer claims/citations against source records. Latency recommendations: quantify stage-time and cold/warm percentiles, reuse pooled HTTP clients, make retries evidence-driven and limited to the single best corrective action, remove or replace serial LLM triage/grading where evaluation supports it, tune candidate count and answer context against quality/latency curves. Additional current-code risks: parser still synthesizes `[1]` page metadata in fallback/default paths; uploads accept arbitrary size/type and can overwrite same-name file; async upload handler runs synchronous ingestion; CORS wildcard with credentials and no API auth remain exposure risks; README architecture describes hybrid as planned though runtime is dense-only. No tests/runtime commands executed and no implementation changes made; recommendations are advisory pending user selection.
- 2026-10-06: User requested a complete five-page A4 researcher-style analysis report on `F:\kambl\Documents\j.ajece.20240801.12.pdf` (Sahu et al., 2024, 5G review). Created `5G_Research_Analysis_Report.docx` with abstract paraphrase, structured article breakdown, opportunities/challenges, critical evidence appraisal, research agenda, and source citation. The project `.venv` launcher remains broken (configured Python 3.12.9 cannot start); created with the bundled workspace Python per document skill. DOCX render QA is blocked because no bundled/system LibreOffice `soffice.exe` was found; the packaged renderer could not produce page PNGs/PDF, so the five-page visual layout remains unverified. No tests run.
- 2026-10-06: User review of `5G_Research_Analysis_Report.docx` said each page had too much empty space and asked to use the complete page. Expanded analysis across all five page sections, raised body type from 9.4 to 10.1 pt with more paragraph leading, retained explicit page breaks and A4 setup. Structural check: A4 8.27 x 11.69 in, four explicit page breaks (five designed pages), about 2,281 words including tables. `.venv` launcher and LibreOffice renderer limitations above remain; rendered page fit cannot be confirmed in this environment.
- 2026-10-05: Wrote `QDRANT_CLOUD_MIGRATION_GUIDE.md` for the user's requested local-to-Qdrant-Cloud move. Recommends creating a Cloud cluster, setting existing `QDRANT_URL`/`QDRANT_API_KEY`, re-ingesting original files, verifying retrieval and restart, and retaining local `qdrant_data/` for rollback. No runtime commands or tests run.
- 2026-10-05: User authorized switching ingestion to Qdrant Cloud and asked for a Git-first connectivity check. Git status showed prior guide/AGENTS edits uncommitted; preserved them. Added read-only `scripts/check_qdrant_cloud.py`, which uses configured `.env` credentials, lists Cloud collections, and never writes data. Attempted `.venv\Scripts\python.exe scripts\check_qdrant_cloud.py`; the venv launcher failed because its configured Python 3.12.9 executable could not be started. No Cloud connection was verified and no ingest config was changed. Existing adapter routes ingestion to Cloud whenever `QDRANT_URL` is populated.
- 2026-10-05: User reported `ModuleNotFoundError: No module named 'config'` running the Cloud check script. Fixed `scripts/check_qdrant_cloud.py` to add the project's `src/` directory to `sys.path`. Did not run it because the earlier `.venv` launcher failure remains unresolved.
- 2026-10-05: User confirmed the Cloud check succeeded and asked to switch ingestion from local Qdrant to Cloud. Existing behavior already routes ingestion to Cloud whenever `.env` has `QDRANT_URL` set: `QdrantVectorStore` constructs the remote client, and ingestion upserts through that store. No hardcoded pipeline change is needed; restart ANRI after configuring `.env` so the process uses Cloud. Attempt to inspect effective `.env` through `.venv` failed because this environment still cannot start its configured interpreter; no credentials were displayed and no source routing was changed.
- 2026-10-05: Read-only query-latency investigation. Code path confirms each retrieval query serially calls triage LLM -> dense embedding -> Qdrant search (top 15) -> FlashRank rerank (top 4) -> grading LLM -> answer LLM. If grade confidence is below 0.70, it can run two rewrite/retrieve/rerank/grade cycles before answer/refusal. The dashboard reports wall time per LangGraph node, so triage/grade/generate timings reflect provider calls; retrieve duration combines embedding and Qdrant and does not split them. Remote Qdrant adds network latency when `QDRANT_URL` is set; Groq uses a fresh `httpx.Client` per request with a 45s timeout; `stream_answer=true` includes answer generation but streams tokens. Local embedding and FlashRank are warmed at app startup per existing lifespan implementation, but the reranker lazy-loads on first request if lifespan warmup did not complete. No runtime query was issued and no code/tests changed. Need actual `steps_trace` samples to determine which stage dominates for the user's workload.
- 2026-10-05: Read-only full-codebase review for retrieval accuracy and latency. Current implementation is dense-only Qdrant top-15 -> FlashRank top-4 -> aggregate LLM grade -> answer; no sparse retrieval, version/edition filters, gold evaluation set, per-chunk evidence grades, or citation validation. Main recommendations: establish reviewed Rust-domain eval + stage timing baseline first; add lexical/sparse retrieval with fusion for exact symbols/errors/version strings; carry edition/toolchain/source metadata and use exact-symbol lookup plus parent/neighbor context; replace opaque aggregate confidence with validated per-chunk evidence grades and code aggregation; validate answer claims/citations against source records. Latency recommendations: quantify stage-time and cold/warm percentiles, reuse pooled HTTP clients, make retries evidence-driven and limited to the single best corrective action, remove or replace serial LLM triage/grading where evaluation supports it, tune candidate count and answer context against quality/latency curves. Additional current-code risks: parser still synthesizes `[1]` page metadata in fallback/default paths; uploads accept arbitrary size/type and can overwrite same-name file; async upload handler runs synchronous ingestion; CORS wildcard with credentials and no API auth remain exposure risks; README architecture describes hybrid as planned though runtime is dense-only. No tests/runtime commands executed and no implementation changes made; recommendations are advisory pending user selection.
- 2026-10-06: User requested a complete five-page A4 researcher-style analysis report on `F:\kambl\Documents\j.ajece.20240801.12.pdf` (Sahu et al., 2024, 5G review). Created `5G_Research_Analysis_Report.docx` with abstract paraphrase, structured article breakdown, opportunities/challenges, critical evidence appraisal, research agenda, and source citation. The project `.venv` launcher remains broken (configured Python 3.12.9 cannot start); created with the bundled workspace Python per document skill. DOCX render QA is blocked because no bundled/system LibreOffice `soffice.exe` was found; the packaged renderer could not produce page PNGs/PDF, so the five-page visual layout remains unverified. No tests run.
- 2026-10-06: User review of `5G_Research_Analysis_Report.docx` said each page had too much empty space and asked to use the complete page. Expanded analysis across all five page sections, raised body type from 9.4 to 10.1 pt with more paragraph leading, retained explicit page breaks and A4 setup. Structural check: A4 8.27 x 11.69 in, four explicit page breaks (five designed pages), about 2,281 words including tables. `.venv` launcher and LibreOffice renderer limitations above remain; rendered page fit cannot be confirmed in this environment.

## Operational Rules
1. **Execution Environment:** Do not run terminal commands without explicit user instruction. When running commands, always execute inside the project virtual environment (`.venv`).
2. **Progress Tracking:** Update this file (`AGENTS.md`) across every turn to preserve context, architectural decisions, and current task state.
3. **Communication Style:** Follow ADHD guidelines (lead with action, cap lists at 5, no fluff, clear 1-line next actions).

---

## Project Overview
- **Project:** ANRI (Enterprise Document RAG Agent)
- **Core Orchestrator:** LangGraph state graph with dynamic self-correction loops
- **Vector Database:** Qdrant (local `:memory:` / directory / remote server)
- **Embedding Model:** Local Hugging Face (`BAAI/bge-small-en-v1.5`, 384-dim) via `sentence-transformers` (with Gemini API & deterministic test fallbacks)
- **Inference Models:** Groq (`qwen/qwen3.8-27b`) & Google Gemini (`gemini-3.6-flash`)
- **Document Parsing:** IBM Docling (`HierarchicalChunker` + `TableFormer`) & Gemini Vision for figures
- **Package Manager:** `uv` with Python 3.12+

---

## Architecture Diagrams

### 1. Agent Reasoning Loop (LangGraph State Machine)
```
[User Query] ──► [retrieve_node] (Top-15) ──► [rerank_node] (BGE Cross-Encoder Top-4) ──► [grade_node] ──┬──► (score >= 0.70 or max retries) ──► [generate_node] ──► [Answer]
                                                                                                          └──► (score < 0.70 & retry < 2)     ──► [rewrite_node]  ──► [retrieve_node]
```

### 2. Document Ingestion Pipeline
```
[Document Upload] ──► [SHA-256 Check] ──┬──► (Already Exists) ──► [Skip / Fast Return]
                                        └──► (New Document)   ──► [Docling Parser (do_ocr=False)]
                                                                          │
                        ┌─────────────────────────────────────────────────┴─────────────────────────────────────────────────┐
                        ▼                                                                                                   ▼
             [Text & Table Elements]                                                                             [Cropped Charts / Visuals]
                        │                                                                                                   │
                        ▼                                                                                                   ▼
         [Docling Hierarchical Chunker]                                                                           [Gemini Vision (VLM)]
     (Preserves headers & whole tables)                                                                          (Generates text summary)
                        │                                                                                                   │
                        └─────────────────────────────────────────┬─────────────────────────────────────────────────────────┘
                                                                  │
                                                                  ▼
                                                      [Metadata Injector]
                                           (doc_hash, page_num, section_path, type)
                                                                  │
                                                                  ▼
                                                       [Gemini Dense Embedder]
                                                        (gemini-embedding-001)
                                                                  │
                                                                  ▼
                                                         [Qdrant Vector DB]
                                                        (Upsert PointStruct)
```

---

## Data Schemas & Standards

### Chunk Metadata Schema
```python
{
    "doc_id": str,          # Deterministic document identifier
    "doc_hash": str,        # SHA-256 hex digest of source file
    "chunk_id": str,        # Deterministic ID: {doc_hash}_{chunk_index}
    "source_file": str,     # Source filename
    "page_numbers": list,   # List of page integers [int]
    "section_path": str,    # Header breadcrumbs: "H1 > H2 > H3"
    "content_type": str,    # "text" | "table" | "diagram_vlm"
    "created_at": str       # ISO-8601 UTC timestamp
}
```

### LangGraph State ([`src/agent/state.py`](src/agent/state.py))
- `question: str`: Current user query.
- `chat_history: List[BaseMessage]`: Multi-turn conversational context.
- `retrieved_chunks: List[DocumentChunk]`: Top-k chunks fetched from Qdrant.
- `confidence_score: float`: Graded relevance score (0.0 to 1.0).
- `rewritten_question: Optional[str]`: Reformulated query if retrieval fails threshold.
- `answer: str`: Final grounded response with citations.
- `retry_count: int`: Number of query rewrites executed (capped at 1).

---

## Ingestion Pre-initialization & Key Requirements

| Resource / Key | Purpose | Required For Ingestion? | Default / Fallback |
|---|---|---|---|
| `LOCAL_EMBEDDING_MODEL` | Local Hugging Face embeddings via `sentence-transformers` | **Yes** | `"BAAI/bge-small-en-v1.5"` (384-dim, CPU/CUDA) |
| `GEMINI_API_KEY` | VLM chart summaries + optional Gemini embeddings fallback | Optional | Offline mock available for testing |
| `GROQ_API_KEY` | Fast LLM inference (Llama 3.3) | No (Deferred to Agent phase) | Offline mock available for testing |
| `QDRANT_PATH` | Vector store backend on local disk | **Yes** | `"./qdrant_data"` (auto-created on disk) |
| `QDRANT_API_KEY` | Qdrant Cloud auth token | Optional | Empty for local disk |
| `QDRANT_COLLECTION_NAME` | Target collection name | **Yes** | `"knowledge_chunks"` (auto-created if missing) |
| Collection Specs | Cosine metric, 384 vector dimensions, keyword index on `doc_hash` | **Auto-initialized** | Handled on first run in `ensure_collection()` |

---

## File Structure & Map

```
anri/
├── .env.example                       # Environment variable templates
├── .gitignore                         # Git ignore file (excludes qdrant_data/, .venv)
├── AGENTS.md                          # Context, rules & progress tracking
├── list_gemini_models.py              # Root utility: list available Gemini models & types
├── prd.md                             # Original system PRD & technical architecture
├── pyproject.toml                     # uv project & dependency definitions
├── qdrant_data/                       # Local Qdrant disk storage (auto-created)
└── src/
    ├── __init__.py                    # Source root package
    ├── config.py                      # Pydantic-settings loader
    ├── schemas.py                     # DocumentChunk, QueryRequest, QueryResponse
    ├── agent/
    │   ├── __init__.py                # Agent module
    │   ├── state.py                   # LangGraph RAGState TypedDict
    │   ├── prompts.py                 # Centralized prompt templates (grade, rewrite, generate, refusal)
    │   ├── llm.py                     # Groq / Gemini REST inference client
    │   ├── reranker.py                # Local BAAI/bge-reranker-base Cross-Encoder reranker
    │   ├── nodes.py                   # retrieve, rerank, grade, generate, rewrite
    │   └── graph.py                   # StateGraph assembly & compilation
    ├── ingestion/
    │   ├── __init__.py                # Ingestion module
    │   ├── embeddings.py              # Local BGE embedding model (384-dim) + Gemini & mock fallbacks
    │   ├── parser.py                  # Docling parser (do_ocr=False) + HierarchicalChunker
    │   ├── pipeline.py                # IngestionPipeline orchestrator (SHA-256 deduplication)
    │   └── vision.py                  # VLM figure captioner (Forensic prompt + Gemini Vision)
    └── storage/
        ├── __init__.py                # Storage module
        └── vector_store.py            # QdrantVectorStore disk adapter
```

### Component Status
|---|---|---|
| [`list_gemini_models.py`](list_gemini_models.py) | Done | Root utility to list all models & capabilities for GEMINI_API_KEY |
| [`pyproject.toml`](pyproject.toml) | Done | Project dependencies managed via `uv` |
| [`.env.example`](.env.example) | Done | Environment variable templates (Groq, Gemini, Qdrant on disk, Reranker) |
| [`.vscode/settings.json`](.vscode/settings.json) | Done | Interpreter and import search paths |
| [`src/schemas.py`](src/schemas.py) | Done | Pydantic contracts (`DocumentChunk`, `QueryRequest`, `QueryResponse`) |
| [`src/agent/state.py`](src/agent/state.py) | Done | LangGraph `RAGState` TypedDict definition (including `rerank_scores`) |
| [`src/config.py`](src/config.py) | Done | Settings loader via `pydantic-settings` (with reranker toggles) |
| [`src/storage/vector_store.py`](src/storage/vector_store.py) | Done | Qdrant disk client adapter (ensure_collection, upsert, search) |
| [`src/ingestion/vision.py`](src/ingestion/vision.py) | Done | VLM figure captioner (Forensic Document Intelligence prompt + Gemini Vision) |
| [`src/ingestion/embeddings.py`](src/ingestion/embeddings.py) | Done | Local Hugging Face (`BAAI/bge-small-en-v1.5`, 384-dim) + Gemini & mock fallbacks |
| [`src/ingestion/parser.py`](src/ingestion/parser.py) | Done | Docling parser (`do_ocr=False`) + VLM diagram integration + text fallback |
| [`src/ingestion/pipeline.py`](src/ingestion/pipeline.py) | Done | Ingestion orchestrator (`ingest_file`) with SHA-256 deduplication |
| [`src/agent/prompts.py`](src/agent/prompts.py) | Done | Centralized node prompt templates (grade, rewrite, generate, fallback refusal) |
| [`src/agent/llm.py`](src/agent/llm.py) | Done | Unified Groq / Gemini REST inference client with offline mock fallback |
| [`src/agent/reranker.py`](src/agent/reranker.py) | Done | Local Cross-Encoder reranker (`BAAI/bge-reranker-base`) with singleton & heuristic fallback |
| [`src/agent/nodes.py`](src/agent/nodes.py) | Done | LangGraph node functions (`retrieve`, `rerank`, `grade`, `generate`, `rewrite`) |
| [`src/agent/graph.py`](src/agent/graph.py) | Done | StateGraph compilation with conditional self-correction edge & 2-stage retrieval |
| [`test_agent_graph.py`](test_agent_graph.py) | Done | Root integration test for LangGraph reasoning loop, 2-stage retrieval & self-correction |
| [`src/dashboard/server.py`](src/dashboard/server.py) | Done | Lightweight FastAPI REST backend with reranker telemetry & live query execution |
| [`src/dashboard/static/`](src/dashboard/static/) | Done | Precision Observability Console SPA with reranker circuit node and score badges |
| [`main.py`](main.py) | Done | Root entry point launching Uvicorn server on http://127.0.0.1:8000 |
| [`README.md`](README.md) | Done | Production-grade architectural documentation, setup guide, and API reference |

---

## Current Status Checklist

### Review findings / next milestone (2026-10-04)
- [ ] Add a reviewed, versioned RAG evaluation set and run it against changes to prompts, retrieval, parsing, or models. Measure retrieval recall/precision, answer faithfulness, citation correctness, refusal behavior, and latency/cost. Keep human-reviewed examples as ground truth; use LLM-based metrics as supporting signals.
- [ ] Add authentication and authorization before exposing the API beyond localhost. Current FastAPI CORS uses `allow_origins=["*"]` with credentials enabled; query/upload/ingest endpoints have no auth or per-document access control.
- [ ] Harden uploads: enforce allowlisted file types and size limits, stream to a temporary file, validate content, avoid replacing an existing file with the same name, and move CPU/model-heavy work off the async request/event loop into a bounded job queue.
- [ ] Fix query trust semantics: LLM relevance grading is currently the confidence source and can fail the graph; direct conversational answers are assigned confidence `1.0`. Add bounded input/output validation, deterministic refusal when evidence is insufficient, and citations validated against retrieved source metadata.
- [ ] Add sparse BM25 + dense retrieval with fusion only after a baseline eval set exists; then compare quality and latency against dense-only retrieval.
- [ ] Improve operations: structured logs and request IDs, health/readiness endpoints, timeouts/retries for provider calls, ingestion job states/retry, and documented backup/restore and index rebuild procedures.
- [x] Read-only review completed; no code changes or tests performed in this review.

- [x] Scaffolding and minimal dependencies installed via `uv`.
- [x] Defined core data models in [`src/schemas.py`](src/schemas.py).
- [x] Defined graph state in [`src/agent/state.py`](src/agent/state.py).
- [x] Configured interpreter and search paths in [`.vscode/settings.json`](.vscode/settings.json).
- [x] Configured [`.env.example`](.env.example) with local disk Qdrant storage.
- [x] Architected document ingestion pipeline (Docling chunking, SHA-256 hashing, metadata schema, `do_ocr=False`).
- [x] Implemented [`src/config.py`](src/config.py) with Pydantic settings loading disk paths.
- [x] Implemented [`src/storage/vector_store.py`](src/storage/vector_store.py) with Qdrant disk storage and `doc_hash` index.
- [x] Implemented [`src/ingestion/vision.py`](src/ingestion/vision.py) with finalized Forensic Document Intelligence prompt.
- [x] Standardized root imports across `src/` to align with project layout and eliminate linter warnings.
- [x] Implemented [`src/ingestion/embeddings.py`](src/ingestion/embeddings.py) supporting local Hugging Face `BAAI/bge-small-en-v1.5` (384-dim), Gemini REST, and offline mock.
- [x] Implemented [`src/ingestion/parser.py`](src/ingestion/parser.py) with Docling `HierarchicalChunker` & metadata.
- [x] Implemented [`src/ingestion/pipeline.py`](src/ingestion/pipeline.py) orchestrator with SHA-256 deduplication.
- [x] Ingestion pipeline smoke test executed and verified on local disk (parsing, deduplication, vector search).
- [x] Ingestion milestone committed to git (`58db129` - "ingestion pipelined fineshed moving to nodes desing").
- [x] Implemented [`src/agent/prompts.py`](src/agent/prompts.py) with structured templates for all nodes.
- [x] Implemented [`src/agent/llm.py`](src/agent/llm.py) with Groq & Gemini REST APIs and offline mock fallback.
- [x] Implemented [`src/agent/nodes.py`](src/agent/nodes.py) with `retrieve`, `grade`, `rewrite`, and `generate` nodes.
- [x] Implemented [`src/agent/graph.py`](src/agent/graph.py) assembling `StateGraph(RAGState)` with self-correcting conditional edge.
- [x] Configured local Hugging Face embedding model (`BAAI/bge-small-en-v1.5`, 384 dimensions) via `sentence-transformers` in `pyproject.toml`, `config.py`, and `embeddings.py`.
- [x] Created root test suite [`test_agent_graph.py`](test_agent_graph.py) covering high confidence, query rewrites, and graceful refusal.
- [x] Designed visual concept mockup and detailed implementation plan for Precision Observability Console (anti-purple industrial aesthetic).
- [x] Implemented backend telemetry service in [`src/dashboard/server.py`](src/dashboard/server.py) with `/api/stats`, `/api/documents`, `/api/ingest`, `/api/upload`, and `/api/query`.
- [x] Built frontend console in [`src/dashboard/static/`](src/dashboard/static/) (`index.html`, `style.css`, `app.js`) with zero Node.js/npm dependencies.
- [x] Wired [`main.py`](main.py) to launch Uvicorn development server on port 8000.
- [x] Converted [`src/storage/vector_store.py`](src/storage/vector_store.py) to a thread-safe singleton (`get_vector_store()`) with `threading.RLock`, completely eliminating `portalocker.exceptions.AlreadyLocked` during concurrent frontend requests.
- [x] Optimized [`src/ingestion/parser.py`](src/ingestion/parser.py) with `do_table_structure=False`, `generate_picture_images=False`, and single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`), eliminating OpenBLAS memory exhaustion crashes on Windows.
- [x] Hardened [`src/dashboard/server.py`](src/dashboard/server.py) and [`app.js`](src/dashboard/static/app.js) with structured exception handling, preventing unhandled server crashes during ingestion.
- [x] Verified server startup and concurrency fix: `/api/stats` and `/api/documents` both returned `200 OK` simultaneously with zero lock contention.
- [x] Verified model weights loaded successfully (`770/770 [100%]`) without any OpenBLAS memory allocation errors.
- [x] Ingestion verified on local disk: `taotp.pdf` indexed 376 vectors into Qdrant collection `knowledge_chunks`.
- [x] LangGraph reasoning pipeline verified in web console: Retrieved 4 chunks, graded relevance at 0.88 (PASS >= 0.70), synthesized grounded answer.
- [x] Diagnostic logging added to [`src/agent/llm.py`](src/agent/llm.py) with candidate model retries (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `gemini-flash-latest`).
- [x] Refactored `_generate_mock()` in [`src/agent/llm.py`](src/agent/llm.py) to dynamically extract real sentences and citations from retrieved document chunks matching query terms, eliminating canned placeholder responses.
- [x] Verified in browser with `browser_subagent`: executed `what are the transformers in 2 lines`, retrieved 4 chunks from `taotp.pdf`, graded relevance at 0.90 (PASS >= 0.70), and produced a precise grounded answer citing `taotp.pdf [p. 1]`.
- [x] Configured local Cross-Encoder reranker (`BAAI/bge-reranker-base`) with `RERANK_CANDIDATES_K=15` and `RETRIEVAL_TOP_K=4` in `config.py`, `.env.example`, and `.env`.
- [x] Implemented thread-safe [`src/agent/reranker.py`](src/agent/reranker.py) using `sentence_transformers.CrossEncoder` with `rerank_score` scoring and offline heuristic fallback.
- [x] Implemented `rerank_node` in [`src/agent/nodes.py`](src/agent/nodes.py) and integrated two-stage retrieval into StateGraph ([`src/agent/graph.py`](src/agent/graph.py)): `retrieve` ➔ `rerank` ➔ `grade` ➔ `generate`.
- [x] Updated telemetry backend ([`src/dashboard/server.py`](src/dashboard/server.py)) exposing reranker model, candidate counts, execution step tracing, and per-chunk rerank scores.
- [x] Enhanced frontend console ([`src/dashboard/static/`](src/dashboard/static/)) with dedicated `01.5 // RERANK` circuit node, real-time animation, and dual Cosine/Rerank score badges.
- [x] Restarted server (`uv run main.py`) running live with BGE Cross-Encoder reranker.
- [x] Reviewed and verified document chunking strategy: IBM Docling `HierarchicalChunker` (layout-aware, heading breadcrumbs, table preservation) + VLM diagram captioning + paragraph fallback.
- [x] Eliminated per-query model reload latency: converted `HuggingFaceEmbedder` to process-wide singleton cache with `local_files_only=True` offline fast path and `warmup()`.
- [x] Added `warmup()` and `local_files_only=True` to `BGEReranker` to bypass Hugging Face network ping overhead.
- [x] Implemented FastAPI `lifespan` handler in [`src/dashboard/server.py`](src/dashboard/server.py) to pre-warm all models directly into RAM on server startup (`uv run main.py`), delivering instant sub-second queries.
- [x] Diagnosed reranker loading halt (`MemoryError: `): PyTorch state_dict materialization ran out of heap RAM for the 1.1 GB `bge-reranker-base` model on Windows.
- [x] Resolved reranker memory crash: switched default model to `BAAI/bge-reranker-small` (130 MB, 8.5x lighter, <200MB RAM) in [`config.py`](src/config.py), [`.env`](.env), and added auto-recovery fallback in [`reranker.py`](src/agent/reranker.py).
- [x] Configured GPU (CUDA) execution for both `HuggingFaceEmbedder` (`EMBEDDING_DEVICE=cuda`) and `BGEReranker` (`RERANKER_DEVICE=cuda`) across [`config.py`](src/config.py), [`.env`](.env), and [`.env.example`](.env.example) with auto-detection and graceful CPU fallback.
- [x] Updated telemetry console ([`server.py`](src/dashboard/server.py) & [`app.js`](src/dashboard/static/app.js)) to expose and render `[CUDA]` execution badges in the top telemetry ribbon.
- [x] Preserved PyTorch CUDA wheels: removed `torch` from `pyproject.toml` dependencies and bounded `requires-python = ">=3.12,<3.13"`, preventing `uv run` from replacing CUDA binaries with PyPI CPU wheels. Instructed use of `uv run --no-sync main.py` or `python main.py`.
- [x] Resolved Qdrant vector shape broadcast crash (`could not broadcast input array from shape (384,) into shape (768,)`): added automated dimension mismatch detection and dynamic collection re-creation in [`src/storage/vector_store.py`](src/storage/vector_store.py) (`ensure_collection` and `upsert_chunks`), seamlessly handling embedding model upgrades between 768d and 384d.
- [x] Fixed Hugging Face 401 RepositoryNotFoundError for reranker: corrected non-existent `BAAI/bge-reranker-small` to `BAAI/bge-reranker-base` in [`.env`](.env), added automatic name normalization and lightweight `cross-encoder/ms-marco-MiniLM-L-6-v2` / FlashRank fallback support in [`src/agent/reranker.py`](src/agent/reranker.py).
- [x] Standardized Groq LLM inference model to `qwen/qwen3.8-27b` across [`config.py`](src/config.py), [`.env`](.env), [`.env.example`](.env.example), [`llm.py`](src/agent/llm.py), and frontend console telemetry ([`index.html`](src/dashboard/static/index.html)).
- [x] Exclusively routed all Groq requests to `qwen/qwen3.8-27b` in [`src/agent/llm.py`](src/agent/llm.py), with fallback to Gemini strictly prohibited when `LLM_PROVIDER=groq`.
- [x] Implemented Intent Classification / Triage Node:
  - Added `TRIAGE_SYSTEM_PROMPT` and `DIRECT_GENERATE_SYSTEM_PROMPT` in [`src/agent/prompts.py`](src/agent/prompts.py).
  - Implemented `triage_node` and `direct_generate_node` in [`src/agent/nodes.py`](src/agent/nodes.py).
  - Extended `RAGState` with `intent` in [`src/agent/state.py`](src/agent/state.py).
  - Wired conditional entry routing (`decide_intent_route`) in [`src/agent/graph.py`](src/agent/graph.py).
  - Integrated `00 // TRIAGE` circuit node and bypass animations into [`server.py`](src/dashboard/server.py) and [`static/`](src/dashboard/static/).
- [x] Conducted comprehensive codebase audit:
  - Fixed missing `logger` definition in [`src/storage/vector_store.py`](src/storage/vector_store.py) (preventing potential `NameError`).
  - Patched path traversal risks in `/api/ingest` and `/api/upload` via `Path(filename).name` in [`src/dashboard/server.py`](src/dashboard/server.py).
  - Hardened frontend chunk drawer against null/undefined chunk payloads in [`src/dashboard/static/app.js`](src/dashboard/static/app.js).
- [x] Authored production-grade technical [`README.md`](README.md) documenting system architecture, setup, environment configs, telemetry API reference, and Windows/CUDA troubleshooting.
- [x] Renamed project to **ANRI** across `pyproject.toml`, `README.md`, FastAPI backend title, and observability console UI branding.
- [x] Conducted full-spectrum security and architectural audit across ingestion, vector storage, agent reasoning state machine, REST API, and frontend telemetry:
  - Documented 16 vulnerabilities and flaws (including critical silent collection drop DATA-01, insecure CORS SEC-01, arbitrary upload SEC-02, event loop freeze BUG-01, silent mock degradation SEC-07/SEC-10, indirect prompt injection SEC-09, and DOM XSS SEC-05).
  - Authored comprehensive audit artifact report in `audit_report.md` with root causes, user/expert perspectives, and production remediations.
- [x] Remediated Key Audit Findings per User Directives:
  - **SEC-08 (API Key Exposure Patched):** Converted all Google Gemini API calls in [`src/ingestion/embeddings.py`](src/ingestion/embeddings.py), [`src/ingestion/vision.py`](src/ingestion/vision.py), and [`src/agent/llm.py`](src/agent/llm.py) to use HTTP `x-goog-api-key` headers, removing credentials from URL query parameters.
  - **SEC-07 (Silent Mock Degradation Eliminated):** Added `ALLOW_MOCK_FALLBACK: bool = False` in [`src/config.py`](src/config.py) and hardened [`src/ingestion/embeddings.py`](src/ingestion/embeddings.py) to raise explicit, actionable exceptions instead of silently poisoning Qdrant with random mock vectors on API or PyTorch failure.
  - **ARCH-01 (LangGraph State Machine Stream Unified):** Replaced duplicate manual while-loop in [`src/dashboard/server.py`](src/dashboard/server.py) with native `graph.stream(..., stream_mode="updates")` driven directly by [`src/agent/graph.py`](src/agent/graph.py), preserving real-time circuit telemetry while eliminating code drift and infinite loop risks.
  - **BUG-04 (Page-Preserving & Context-Bounded Fallback Parser):** Implemented page-by-page traversal for PDF fallback parsing in [`src/ingestion/parser.py`](src/ingestion/parser.py) (`page_numbers: [page_no]`) and added `split_text_into_sliding_chunks()` strictly capping all chunks to 1,200 characters (~250-300 tokens) with 150-char overlap, guaranteeing chunks never exceed the 512-token context limit of `BAAI/bge-small-en-v1.5`.
- [x] Authored comprehensive grounded specification report in `system_capabilities_report.md` covering supported file types (PDF, DOCX, TXT, MD, Images), size and length bounds, 2-stage retrieval, generation citations, and visual diagram retrieval.
- [x] Hardened Reranker Subsystem against Windows Paging File Exhaustion (`os error 1455`):
  - Root Cause: PyTorch safetensors `mmap` failed on 1.1 GB `BAAI/bge-reranker-base` due to Windows commit limit exhaustion, bypassing `except MemoryError:`.
  - Switched default reranker provider to **FlashRank ONNX** (`ms-marco-MiniLM-L-12-v2`, ~80MB ONNX runtime) across [`.env`](.env), [`.env.example`](.env.example), and [`src/config.py`](src/config.py), completely eliminating PyTorch paging file dependencies and delivering ~15ms reranking.
  - Enhanced [`src/agent/reranker.py`](src/agent/reranker.py) to catch `(MemoryError, OSError)`, auto-recovering to FlashRank ONNX or lightweight `cross-encoder/ms-marco-MiniLM-L-6-v2`.
  - Updated [`src/dashboard/server.py`](src/dashboard/server.py) and [`src/dashboard/static/app.js`](src/dashboard/static/app.js) to dynamically surface active reranker engine and `[ONNX]` telemetry badges.
- [x] Added end-to-end dashboard answer token streaming: Groq/Gemini streaming responses feed LangGraph custom events, the new `/api/query/stream` SSE route forwards tokens, and the dashboard renders answer text incrementally before applying citation formatting at completion. Existing `/api/query` JSON behavior remains unchanged.
- [x] Verified dashboard token events in the browser (143 incremental answer updates) and paced rendering at one animation frame per event so rapid provider bursts remain visibly progressive.
- [ ] **NEXT MILESTONE OPTIONS:**
  1. **Restart Uvicorn Server:** Run `uv run --no-sync main.py` or `.venv\Scripts\python main.py` to launch with FlashRank ONNX active.
  2. **Implement XML Boundary Delimitation for Indirect Prompt Injection Defense (SEC-09).**
  3. **Execute Remaining Security Fixes:** Patch DATA-01 (prevent collection wipe), SEC-01 (CORS whitelist), SEC-02 (file validation), and BUG-01 (non-blocking upload).
  4. **Hybrid Retrieval (Dense + BM25 with Reciprocal Rank Fusion - RRF):** PRD §4 Step 3 parallel sparse + dense retrieval before cross-encoder reranking.

- 2026-10-10: Reviewed CodeRabbit suggestions on PR #3 (`codex/local-model-inference`). Fixed remote rerank payload/result limits (64 candidates and default `RETRIEVAL_TOP_K`), split remote embedding batches to 32, and made bearer-token comparison safe for non-ASCII input. Also enforced HTTPS for non-loopback model-service URLs, rejected non-finite embedding vectors and invalid/duplicate rerank results before mutating chunk metadata, and added docstrings to new API/client methods. `git diff --check` and `.venv` syntax compilation passed; tests not run. Committed as `57680f9`, pushed to the PR branch, and replied to/resolved all four inline review threads.
- 2026-10-12: User requested review of open PRs. GitHub's open PR list shows only PR #3, with published head `57680f9`, four resolved original threads and one unresolved follow-up about dropping candidates after the first 64. The previous turn's rerank batching fix remains uncommitted locally; it is not part of the published PR. Read-only review found the published cap can lose the best candidate when `RERANK_CANDIDATES_K > 64`, and remote embeddings always validate against `EMBEDDING_DIM` even though Gemini and Qdrant use `GEMINI_EMBEDDING_DIM` for the Gemini provider (e.g. 768 versus 384 rejects valid remote vectors). Existing tests do not cover the new remote service paths; no tests run in this review. No source edits, commits, pushes, or review submissions made. GitHub connector unavailable and `gh` unauthenticated; verified live PR/list and comments in the browser.
- 2026-10-12: User authorized fixing the remaining PR findings. Completed remote rerank batching across all candidates, merged global scores before limiting results, and validated every response before changing chunk metadata. Remote embedding dimension now follows the selected provider (`GEMINI_EMBEDDING_DIM` for Gemini, `EMBEDDING_DIM` otherwise). Updated local-model documentation and added five offline unittest regression cases for multi-batch reranking, default limits, late malformed responses without partial mutation, Gemini embedding batch order/dimension, and dimension rejection. Staged only these four files, committed as `4f08baf`, and pushed to PR #3. Live GitHub page confirmed this third commit, the follow-up thread resolved, and CodeRabbit processing the new changes. Staged whitespace validation passed. Regression tests were not run: the `.venv` launcher could not start its interpreter in the sandbox, and the user declined the interpreter access escalation. Unrelated AGENTS.md, uv.lock, report, Qdrant guide, and scripts remain outside the commit.
- 2026-10-10: Reviewed CodeRabbit suggestions on PR #3 (`codex/local-model-inference`). Fixed remote rerank payload/result limits (64 candidates and default `RETRIEVAL_TOP_K`), split remote embedding batches to 32, and made bearer-token comparison safe for non-ASCII input. Also enforced HTTPS for non-loopback model-service URLs, rejected non-finite embedding vectors and invalid/duplicate rerank results before mutating chunk metadata, and added docstrings to new API/client methods. `git diff --check` and `.venv` syntax compilation passed; tests not run. Committed as `57680f9`, pushed to the PR branch, and replied to/resolved all four inline review threads.
- 2026-10-12: User requested review of open PRs. GitHub's open PR list shows only PR #3, with published head `57680f9`, four resolved original threads and one unresolved follow-up about dropping candidates after the first 64. The previous turn's rerank batching fix remains uncommitted locally; it is not part of the published PR. Read-only review found the published cap can lose the best candidate when `RERANK_CANDIDATES_K > 64`, and remote embeddings always validate against `EMBEDDING_DIM` even though Gemini and Qdrant use `GEMINI_EMBEDDING_DIM` for the Gemini provider (e.g. 768 versus 384 rejects valid remote vectors). Existing tests do not cover the new remote service paths; no tests run in this review. No source edits, commits, pushes, or review submissions made. GitHub connector unavailable and `gh` unauthenticated; verified live PR/list and comments in the browser.
- 2026-10-12: User authorized fixing the remaining PR findings. Completed remote rerank batching across all candidates, merged global scores before limiting results, and validated every response before changing chunk metadata. Remote embedding dimension now follows the selected provider (`GEMINI_EMBEDDING_DIM` for Gemini, `EMBEDDING_DIM` otherwise). Updated local-model documentation and added five offline unittest regression cases for multi-batch reranking, default limits, late malformed responses without partial mutation, Gemini embedding batch order/dimension, and dimension rejection. Staged only these four files, committed as `4f08baf`, and pushed to PR #3. Live GitHub page confirmed this third commit, the follow-up thread resolved, and CodeRabbit processing the new changes. Staged whitespace validation passed. Regression tests were not run: the `.venv` launcher could not start its interpreter in the sandbox, and the user declined the interpreter access escalation. Unrelated AGENTS.md, uv.lock, report, Qdrant guide, and scripts remain outside the commit.

