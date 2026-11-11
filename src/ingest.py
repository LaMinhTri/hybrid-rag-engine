"""PDF text extraction and overlapping chunking pipeline."""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Sequence
from pathlib import Path

from pypdf import PdfReader

from src.schemas import DocumentChunk

logger = logging.getLogger(__name__)

_HYPHEN_LINEBREAK_RE = re.compile(r"(\w)-\s*\n\s*(\w)")
_MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_SENTENCE_BOUNDARIES = ("\n\n", ". ", "? ", "! ", "; ", "\n", " ")


def clean_text(text: str) -> str:
    """Normalize PDF-extracted text while preserving paragraph breaks."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHAR_RE.sub("", cleaned)
    cleaned = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = "\n".join(line.strip() for line in cleaned.split("\n"))
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def make_chunk_id(source: str, page: int, chunk_index: int) -> str:
    """Return a deterministic UUIDv5 string for idempotent Qdrant upserts."""
    key = f"hybrid-rag-engine::{source}::page={page}::chunk={chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def _find_split_point(text: str, start: int, max_end: int) -> int:
    """Find a clean natural split point in the back half of [start, max_end]."""
    window = text[start:max_end]
    min_offset = len(window) // 2

    for sep in _SENTENCE_BOUNDARIES:
        idx = window.rfind(sep)
        if idx >= min_offset:
            # Keep punctuation attached to the preceding chunk; strip separator whitespace later
            if sep in {". ", "? ", "! ", "; "}:
                return start + idx + 1
            return start + idx

    return max_end


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 160,
) -> list[str]:
    """Split text into overlapping character chunks with boundary awareness.

    Args:
        text: Input string to split.
        chunk_size: Maximum target size (characters) per chunk.
        chunk_overlap: Number of overlapping characters carried from the previous chunk.

    Returns:
        Ordered list of non-empty text chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be greater than or equal to 0.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")

    cleaned = clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    text_len = len(cleaned)
    start = 0

    while start < text_len:
        max_end = min(start + chunk_size, text_len)
        if max_end < text_len:
            end = _find_split_point(cleaned, start, max_end)
        else:
            end = text_len

        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(segment)

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        # Skip leading whitespace at the next chunk boundary without stalling progress
        while next_start < text_len and cleaned[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def extract_pdf_pages(pdf_path: str | Path) -> tuple[list[tuple[int, str]], int]:
    """Extract cleaned text from every non-empty page of a PDF file.

    Returns:
        A tuple of (list of (1-indexed page number, cleaned page text), total_pages).
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    reader = PdfReader(str(path))
    total_pages = len(reader.pages)
    extracted: list[tuple[int, str]] = []

    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_text(raw_text)
        if cleaned:
            extracted.append((idx, cleaned))

    return extracted, total_pages


def ingest_pdf(
    pdf_path: str | Path,
    chunk_size: int = 800,
    chunk_overlap: int = 160,
) -> tuple[list[DocumentChunk], int]:
    """Extract and chunk a single PDF file into DocumentChunk objects.

    Returns:
        A tuple of (chunks, pages_processed).
    """
    path = Path(pdf_path)
    pages, total_pages = extract_pdf_pages(path)
    source_name = path.name
    chunks: list[DocumentChunk] = []

    for page_num, page_text in pages:
        page_chunks = chunk_text(
            page_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for chunk_index, content in enumerate(page_chunks):
            chunks.append(
                DocumentChunk(
                    chunk_id=make_chunk_id(source_name, page_num, chunk_index),
                    text=content,
                    source=source_name,
                    page=page_num,
                    chunk_index=chunk_index,
                    total_pages=total_pages,
                    metadata={
                        "file_path": str(path),
                        "char_count": len(content),
                    },
                )
            )

    logger.info(
        "Ingested %s: %d non-empty pages (%d total) -> %d chunks",
        source_name,
        len(pages),
        total_pages,
        len(chunks),
    )
    return chunks, len(pages)


def ingest_files(
    file_paths: Sequence[str | Path],
    chunk_size: int = 800,
    chunk_overlap: int = 160,
) -> tuple[list[DocumentChunk], list[str], int]:
    """Ingest an explicit sequence of PDF files.

    Returns:
        A tuple of (all_chunks, processed_source_names, total_pages_processed).
    """
    all_chunks: list[DocumentChunk] = []
    sources: list[str] = []
    total_pages_processed = 0

    for raw_path in file_paths:
        path = Path(raw_path)
        if path.suffix.lower() != ".pdf":
            logger.warning("Skipping non-PDF file: %s", path)
            continue
        file_chunks, pages_processed = ingest_pdf(
            path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(file_chunks)
        sources.append(path.name)
        total_pages_processed += pages_processed

    return all_chunks, sources, total_pages_processed


def ingest_directory(
    data_dir: str | Path,
    chunk_size: int = 800,
    chunk_overlap: int = 160,
) -> tuple[list[DocumentChunk], list[str], int]:
    """Recursively discover and ingest all PDFs in a directory.

    Returns:
        A tuple of (all_chunks, processed_source_names, total_pages_processed).
    """
    directory = Path(data_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Data directory not found: {directory}")

    pdf_files = sorted(directory.rglob("*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found in %s", directory)
        return [], [], 0

    return ingest_files(
        pdf_files,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
