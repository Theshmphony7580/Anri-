"""Document parser with Docling primary extraction, per-page Jina OCR, hash caching, and token-bounded heading chunking."""

from datetime import datetime, timezone
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from schemas import DocumentChunk
from config import get_settings
from ingestion.vision import VLMVisionCaptioner

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
_PARSE_CACHE_VERSION = 1
_MIN_TEXT_LAYER_CHARS = 20
_TOKENIZER_LOCK_INIT = False
_TIKTOKEN_ENC = None


def compute_file_sha256(file_path: str) -> str:
    """Compute deterministic SHA-256 hex digest for a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _get_tiktoken_encoder():
    """Lazily load `cl100k_base` tiktoken encoder when installed."""
    global _TOKENIZER_LOCK_INIT, _TIKTOKEN_ENC
    if not _TOKENIZER_LOCK_INIT:
        _TOKENIZER_LOCK_INIT = True
        try:
            import tiktoken
            _TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _TIKTOKEN_ENC = None
    return _TIKTOKEN_ENC


def count_tokens(text: str) -> int:
    """Count tokens using `cl100k_base` when available, else deterministic regex token estimation."""
    if not text:
        return 0
    enc = _get_tiktoken_encoder()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    # Deterministic subword-aware fallback (~1.15x punctuation/word units)
    units = re.findall(r"\w+|[^\w\s]", text)
    return max(1, int(round(len(units) * 1.15))) if text.strip() else 0


def _encode_tokens(text: str) -> List[Any]:
    enc = _get_tiktoken_encoder()
    if enc is not None:
        return enc.encode(text, disallowed_special=())
    return re.findall(r"\S+\s*", text)


def _decode_tokens(tokens: List[Any]) -> str:
    enc = _get_tiktoken_encoder()
    if enc is not None:
        return enc.decode(tokens).strip()
    return "".join(tokens).strip()


def split_text_into_token_chunks(
    text: str,
    max_tokens: int = 650,
    overlap_tokens: int = 80,
) -> List[str]:
    """Split text into semantically cohesive chunks strictly bounded by `max_tokens` with token overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []

    max_tokens = max(50, max_tokens)
    overlap_tokens = max(0, min(overlap_tokens, max_tokens // 2))

    if count_tokens(cleaned) <= max_tokens:
        return [cleaned]

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [cleaned]

    atomic_units: List[str] = []
    for para in paragraphs:
        if count_tokens(para) <= max_tokens:
            atomic_units.append(para)
            continue

        lines = [line.strip() for line in para.split("\n") if line.strip()]
        for line in lines:
            if count_tokens(line) <= max_tokens:
                atomic_units.append(line)
                continue

            sentences = re.split(r"(?<=[.!?])\s+", line)
            for sent in sentences:
                sent_clean = sent.strip()
                if not sent_clean:
                    continue
                if count_tokens(sent_clean) <= max_tokens:
                    atomic_units.append(sent_clean)
                else:
                    toks = _encode_tokens(sent_clean)
                    step = max(16, max_tokens - overlap_tokens)
                    for i in range(0, len(toks), step):
                        piece = _decode_tokens(toks[i : i + max_tokens])
                        if piece:
                            atomic_units.append(piece)

    chunks: List[str] = []
    current_units: List[str] = []

    for unit in atomic_units:
        candidate = "\n\n".join(current_units + [unit]).strip() if current_units else unit
        if current_units and count_tokens(candidate) > max_tokens:
            combined = "\n\n".join(current_units).strip()
            chunks.append(combined)

            if overlap_tokens > 0:
                tail_tokens = _encode_tokens(combined)[-overlap_tokens:]
                overlap_text = _decode_tokens(tail_tokens)
                if overlap_text and count_tokens(f"{overlap_text}\n\n{unit}") <= max_tokens:
                    current_units = [overlap_text, unit]
                else:
                    current_units = [unit]
            else:
                current_units = [unit]
        else:
            current_units.append(unit)

    if current_units:
        combined = "\n\n".join(current_units).strip()
        if combined and (not chunks or chunks[-1] != combined):
            chunks.append(combined)

    # Final hard token bound
    final_chunks: List[str] = []
    for chunk in chunks:
        if count_tokens(chunk) <= max_tokens:
            final_chunks.append(chunk)
        else:
            toks = _encode_tokens(chunk)
            step = max(16, max_tokens - overlap_tokens)
            for i in range(0, len(toks), step):
                piece = _decode_tokens(toks[i : i + max_tokens])
                if piece:
                    final_chunks.append(piece)

    return final_chunks


def _format_page_range(page_numbers: List[int]) -> str:
    """Build deterministic page-range tag from sorted unique positive page numbers."""
    valid = sorted({int(p) for p in page_numbers if isinstance(p, int) and p > 0})
    if not valid:
        return "p0"
    if len(valid) == 1:
        return f"p{valid[0]}"
    return f"p{valid[0]}-{valid[-1]}"


def _render_pdf_page_png(file_path: str, page_no: int) -> Optional[bytes]:
    """Render a single 1-indexed PDF page to PNG bytes only when needed for OCR."""
    try:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(file_path)
        try:
            if page_no < 1 or page_no > len(pdf):
                return None
            page = pdf[page_no - 1]
            bitmap = page.render(scale=2.0)
            pil_image = bitmap.to_pil()
            extrema = pil_image.convert("L").getextrema()
            if extrema and extrema[0] == extrema[1]:
                # Uniformly blank page (e.g., all white separator) -> skip OCR
                return None
            buf = io.BytesIO()
            pil_image.save(buf, format="PNG")
            return buf.getvalue()
        finally:
            pdf.close()
    except Exception as err:
        logger.warning(f"[DocumentParser] Could not render page {page_no} of '{file_path}' for OCR: {err}")
        return None


def _extract_docling_page_numbers(chunk: Any) -> List[int]:
    """Extract sorted 1-indexed page numbers from Docling chunk metadata provenance."""
    pages = set()
    meta = getattr(chunk, "meta", None)
    if meta is None:
        return []

    direct_pages = getattr(meta, "page_numbers", None) or []
    for p in direct_pages:
        if isinstance(p, int) and p > 0:
            pages.add(p)

    for doc_item in getattr(meta, "doc_items", None) or []:
        for prov in getattr(doc_item, "prov", None) or []:
            page_no = getattr(prov, "page_no", None)
            if isinstance(page_no, int) and page_no > 0:
                pages.add(page_no)

    return sorted(pages)


class DocumentParser:
    """
    Parses digital documents using IBM Docling as primary parser (`pypdf`/text strictly as fallback).
    Triggers `jina-ocr-v1` per page only when a page lacks a text layer, caches parsed blocks by
    file SHA-256 hash, chunks by heading (`section_path`) then token limit, and emits deterministic IDs.
    """

    def __init__(self, vision_captioner: Optional[VLMVisionCaptioner] = None):
        self.settings = get_settings()
        self.vision_captioner = vision_captioner or VLMVisionCaptioner()

    def parse_document(self, file_path: str) -> List[DocumentChunk]:
        """Parse a document or image file into deterministic, token-bounded DocumentChunk instances."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        doc_hash = compute_file_sha256(file_path)
        source_path = Path(file_path)
        source_name = source_path.name
        now_iso = datetime.now(timezone.utc).isoformat()

        blocks = self._load_cached_blocks(doc_hash)
        if blocks is not None:
            print(f"[DocumentParser] Parse cache hit for '{source_name}' ({doc_hash[:10]}...).")
        else:
            if source_path.suffix.lower() in IMAGE_EXTENSIONS:
                blocks = self._extract_image_blocks(file_path)
            else:
                blocks = self._extract_document_blocks(file_path, source_name)
            if blocks:
                self._save_cached_blocks(doc_hash, source_name, blocks)

        return self._chunk_blocks_to_documents(
            blocks=blocks,
            doc_hash=doc_hash,
            source_name=source_name,
            timestamp=now_iso,
        )

    def _cache_file_path(self, doc_hash: str) -> Path:
        cache_dir = Path(getattr(self.settings, "PARSE_CACHE_DIR", "cache/parsed"))
        return cache_dir / f"{doc_hash}.json"

    def _cache_signature(self) -> Dict[str, Any]:
        return {
            "version": _PARSE_CACHE_VERSION,
            "do_table_structure": getattr(self.settings, "DO_TABLE_STRUCTURE", False),
            "generate_picture_images": getattr(self.settings, "GENERATE_PICTURE_IMAGES", False),
            "enable_per_page_ocr": getattr(self.settings, "ENABLE_PER_PAGE_OCR", True),
            "vision_provider": getattr(self.settings, "VISION_PROVIDER", "jina"),
        }

    def _load_cached_blocks(self, doc_hash: str) -> Optional[List[Dict[str, Any]]]:
        if not getattr(self.settings, "ENABLE_PARSE_CACHE", True):
            return None
        cache_path = self._cache_file_path(doc_hash)
        if not cache_path.exists():
            return None
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if payload.get("doc_hash") != doc_hash:
                return None
            if payload.get("signature") != self._cache_signature():
                return None
            blocks = payload.get("blocks")
            if isinstance(blocks, list) and blocks:
                return blocks
        except Exception as err:
            logger.warning(f"[DocumentParser] Ignoring corrupted parse cache '{cache_path}': {err}")
        return None

    def _save_cached_blocks(self, doc_hash: str, source_name: str, blocks: List[Dict[str, Any]]) -> None:
        if not getattr(self.settings, "ENABLE_PARSE_CACHE", True):
            return
        cache_path = self._cache_file_path(doc_hash)
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(".json.tmp")
            payload = {
                "doc_hash": doc_hash,
                "source_file": source_name,
                "cached_at": datetime.now(timezone.utc).isoformat(),
                "signature": self._cache_signature(),
                "blocks": blocks,
            }
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, cache_path)
        except Exception as err:
            logger.warning(f"[DocumentParser] Failed to write parse cache '{cache_path}': {err}")

    def _extract_image_blocks(self, file_path: str) -> List[Dict[str, Any]]:
        """Extract structured VLM/OCR description for a standalone image file."""
        with open(file_path, "rb") as f:
            raw_bytes = f.read()

        suffix = Path(file_path).suffix.lower()
        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".bmp": "image/bmp",
            ".tiff": "image/tiff",
        }
        mime_type = mime_map.get(suffix, "image/png")
        caption = self.vision_captioner.describe_figure(raw_bytes, mime_type=mime_type)
        return [
            {
                "page_numbers": [],
                "section_path": "Standalone Figure",
                "content_type": "diagram_vlm",
                "text": f"### Visual Figure Description\n{caption}",
            }
        ]

    def _extract_document_blocks(self, file_path: str, source_name: str) -> List[Dict[str, Any]]:
        """Run Docling as primary parser; fall back to pypdf/text only if Docling fails."""
        try:
            return self._extract_with_docling(file_path, source_name)
        except Exception as e:
            print(f"[DocumentParser] Docling primary parser failed ({e}). Falling back cleanly.")
            return self._fallback_extract_blocks(file_path, source_name)

    def _extract_with_docling(self, file_path: str, source_name: str) -> List[Dict[str, Any]]:
        """Extract layout-aware blocks via Docling, triggering per-page OCR only on textless PDF pages."""
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.chunking import HierarchicalChunker

        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = False
        pipeline_options.do_table_structure = getattr(self.settings, "DO_TABLE_STRUCTURE", False)
        pipeline_options.force_backend_text = getattr(self.settings, "FORCE_BACKEND_TEXT", True)
        pipeline_options.generate_page_images = False
        pipeline_options.generate_picture_images = getattr(self.settings, "GENERATE_PICTURE_IMAGES", False)
        pipeline_options.generate_table_images = False

        print(f"[DocumentParser] Converting '{source_name}' with Docling (force_backend_text={pipeline_options.force_backend_text})...")
        start_t = datetime.now()

        converter = DocumentConverter(
            format_options={"pdf": PdfFormatOption(pipeline_options=pipeline_options)}
        )
        result = converter.convert(file_path)
        doc = result.document
        chunker = HierarchicalChunker()
        docling_chunks = list(chunker.chunk(doc))
        elapsed = (datetime.now() - start_t).total_seconds()
        print(f"[DocumentParser] Docling converted '{source_name}' in {elapsed:.2f}s ({len(docling_chunks)} raw blocks).")

        blocks: List[Dict[str, Any]] = []
        chars_per_page: Dict[int, int] = {}

        for c in docling_chunks:
            text = (getattr(c, "text", "") or "").strip()
            if not text:
                continue
            page_nums = _extract_docling_page_numbers(c)
            for p in page_nums:
                chars_per_page[p] = chars_per_page.get(p, 0) + len(re.sub(r"\s+", "", text))
            headings = getattr(getattr(c, "meta", None), "headings", None) or []
            section_path = " > ".join(str(h).strip() for h in headings if str(h).strip()) or "Main"
            content_type = "table" if getattr(getattr(c, "meta", None), "is_table", False) else "text"
            blocks.append(
                {
                    "page_numbers": page_nums,
                    "section_path": section_path,
                    "content_type": content_type,
                    "text": text,
                }
            )

        # Per-page OCR trigger for PDFs: only send pages without a meaningful text layer
        is_pdf = Path(file_path).suffix.lower() == ".pdf"
        if is_pdf and getattr(self.settings, "ENABLE_PER_PAGE_OCR", True):
            doc_pages = getattr(doc, "pages", None) or {}
            all_page_nos = sorted(p for p in doc_pages.keys() if isinstance(p, int) and p > 0)
            ocr_blocks = self._ocr_missing_pdf_pages(file_path, all_page_nos, chars_per_page)
            if ocr_blocks:
                blocks.extend(ocr_blocks)
                blocks.sort(key=lambda b: b["page_numbers"][0] if b["page_numbers"] else 10**9)

        # Optional figure extraction via Vision model
        if getattr(self.settings, "GENERATE_PICTURE_IMAGES", False) and hasattr(doc, "pictures") and doc.pictures:
            for p_idx, picture in enumerate(doc.pictures):
                try:
                    pil_image = picture.get_image(doc)
                    if not pil_image:
                        continue
                    img_byte_arr = io.BytesIO()
                    pil_image.save(img_byte_arr, format="PNG")
                    raw_bytes = img_byte_arr.getvalue()

                    page_no = None
                    if getattr(picture, "prov", None):
                        page_no = getattr(picture.prov[0], "page_no", None)
                    elif hasattr(picture, "page_no"):
                        page_no = picture.page_no

                    doc_caption = ""
                    if getattr(picture, "captions", None):
                        doc_caption = " ".join(getattr(cap, "text", str(cap)) for cap in picture.captions if cap).strip()

                    caption = self.vision_captioner.describe_figure(raw_bytes, mime_type="image/png")
                    if caption.strip():
                        page_list = [int(page_no)] if isinstance(page_no, int) and page_no > 0 else []
                        sec = f"Page {page_no} > Figures & Diagrams" if page_list else "Figures & Diagrams"
                        header = (
                            f"### Visual Figure ({doc_caption})"
                            if doc_caption
                            else "### Visual Figure"
                        )
                        blocks.append(
                            {
                                "page_numbers": page_list,
                                "section_path": sec,
                                "content_type": "diagram_vlm",
                                "text": f"{header}\n{caption.strip()}",
                            }
                        )
                except Exception as err:
                    logger.warning(f"[DocumentParser] Figure #{p_idx} extraction skipped ({err}).")

        return blocks

    def _ocr_missing_pdf_pages(
        self,
        file_path: str,
        all_page_nos: List[int],
        chars_per_page: Dict[int, int],
    ) -> List[Dict[str, Any]]:
        """Trigger `jina-ocr-v1` strictly per PDF page where extracted text layer is empty/insufficient."""
        ocr_blocks: List[Dict[str, Any]] = []
        for page_no in all_page_nos:
            if chars_per_page.get(page_no, 0) >= _MIN_TEXT_LAYER_CHARS:
                continue

            png_bytes = _render_pdf_page_png(file_path, page_no)
            if not png_bytes:
                continue

            try:
                print(f"[DocumentParser] Page {page_no} lacks text layer -> invoking per-page OCR...")
                ocr_text = self.vision_captioner.ocr_page(png_bytes, mime_type="image/png").strip()
                if ocr_text:
                    ocr_blocks.append(
                        {
                            "page_numbers": [page_no],
                            "section_path": f"Page {page_no} (OCR)",
                            "content_type": "text",
                            "text": ocr_text,
                        }
                    )
            except Exception as ocr_err:
                logger.warning(f"[DocumentParser] Per-page OCR failed on page {page_no}: {ocr_err}")

        return ocr_blocks

    def _fallback_extract_blocks(self, file_path: str, source_name: str) -> List[Dict[str, Any]]:
        """Fallback extraction using `pypdf` for PDFs (with per-page OCR) or heading-aware text parsing."""
        suffix = Path(file_path).suffix.lower()
        blocks: List[Dict[str, Any]] = []

        if suffix == ".pdf":
            import pypdf
            reader = pypdf.PdfReader(file_path)
            chars_per_page: Dict[int, int] = {}
            all_page_nos: List[int] = []

            for page_idx, page in enumerate(reader.pages):
                page_no = page_idx + 1
                all_page_nos.append(page_no)
                page_text = (page.extract_text() or "").strip()
                chars_per_page[page_no] = len(re.sub(r"\s+", "", page_text))
                if chars_per_page[page_no] >= _MIN_TEXT_LAYER_CHARS:
                    blocks.append(
                        {
                            "page_numbers": [page_no],
                            "section_path": f"Page {page_no}",
                            "content_type": "text",
                            "text": page_text,
                        }
                    )

            if getattr(self.settings, "ENABLE_PER_PAGE_OCR", True):
                blocks.extend(self._ocr_missing_pdf_pages(file_path, all_page_nos, chars_per_page))

            blocks.sort(key=lambda b: (b["page_numbers"][0] if b["page_numbers"] else 0))
            return blocks

        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            full_text = f.read()

        return self._split_markdown_by_headings(full_text)

    @staticmethod
    def _split_markdown_by_headings(full_text: str) -> List[Dict[str, Any]]:
        """Group plain text or Markdown into heading-scoped blocks before token chunking."""
        blocks: List[Dict[str, Any]] = []
        heading_stack: List[Tuple[int, str]] = []
        buffer_lines: List[str] = []

        def flush_buffer() -> None:
            text = "\n".join(buffer_lines).strip()
            buffer_lines.clear()
            if not text:
                return
            sec = " > ".join(title for _, title in heading_stack) or "Document"
            blocks.append(
                {
                    "page_numbers": [],
                    "section_path": sec,
                    "content_type": "text",
                    "text": text,
                }
            )

        for line in full_text.splitlines():
            match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
            if match:
                flush_buffer()
                level = len(match.group(1))
                title = match.group(2).strip()
                heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
                heading_stack.append((level, title))
            else:
                buffer_lines.append(line)

        flush_buffer()
        return blocks

    def _chunk_blocks_to_documents(
        self,
        blocks: List[Dict[str, Any]],
        doc_hash: str,
        source_name: str,
        timestamp: str,
    ) -> List[DocumentChunk]:
        """Chunk blocks by `section_path` boundary first, then enforce token limits and deterministic IDs."""
        if not blocks:
            return []

        max_tokens = getattr(self.settings, "CHUNK_MAX_TOKENS", 650)
        overlap_tokens = getattr(self.settings, "CHUNK_OVERLAP_TOKENS", 80)

        # Step 1: Merge consecutive text blocks only within the same heading (`section_path`)
        grouped_sections: List[Dict[str, Any]] = []
        for blk in blocks:
            text = (blk.get("text") or "").strip()
            if not text:
                continue
            section = blk.get("section_path") or "Main"
            ctype = blk.get("content_type") or "text"
            pages = [int(p) for p in (blk.get("page_numbers") or []) if isinstance(p, int) and p > 0]

            if (
                grouped_sections
                and ctype == "text"
                and grouped_sections[-1]["content_type"] == "text"
                and grouped_sections[-1]["section_path"] == section
            ):
                candidate = f"{grouped_sections[-1]['text']}\n\n{text}"
                if count_tokens(candidate) <= max_tokens:
                    grouped_sections[-1]["text"] = candidate
                    grouped_sections[-1]["page_numbers"] = sorted(set(grouped_sections[-1]["page_numbers"] + pages))
                    continue

            grouped_sections.append(
                {
                    "page_numbers": sorted(set(pages)),
                    "section_path": section,
                    "content_type": ctype,
                    "text": text,
                }
            )

        # Step 2: Enforce max token size per section and assign deterministic IDs from (doc_hash, page_range, index)
        parsed_chunks: List[DocumentChunk] = []
        chunk_counter = 0

        for sec_blk in grouped_sections:
            sub_texts = split_text_into_token_chunks(
                sec_blk["text"],
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
            )
            page_nums = sec_blk["page_numbers"]
            page_range = _format_page_range(page_nums)

            for sub_text in sub_texts:
                chunk_id = f"{doc_hash}_{page_range}_{chunk_counter:04d}"
                meta: Dict[str, Any] = {
                    "doc_hash": doc_hash,
                    "chunk_id": chunk_id,
                    "source_file": source_name,
                    "page_numbers": page_nums,
                    "page_range": page_range,
                    "section_path": sec_blk["section_path"],
                    "content_type": sec_blk["content_type"],
                    "token_count": count_tokens(sub_text),
                    "created_at": timestamp,
                }
                parsed_chunks.append(
                    DocumentChunk(
                        id=chunk_id,
                        text=sub_text,
                        metadata=meta,
                    )
                )
                chunk_counter += 1

        return parsed_chunks
