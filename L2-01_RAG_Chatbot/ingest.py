"""Document ingestion and chunking utilities for L2-01 RAG Chatbot."""

from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class DocumentChunk:
    """Represents a single text chunk with source metadata."""

    chunk_id: str
    source: str
    text: str


def load_text_file(path: Path) -> str:
    """Read a UTF-8 plain text file."""
    return path.read_text(encoding="utf-8", errors="ignore")


def load_pdf_file(path: Path) -> str:
    """Extract text from a PDF file using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError("Install pypdf to ingest PDF files: pip install pypdf") from exc

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    """Split text into overlapping character-level chunks aligned on whitespace."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: List[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            space_idx = cleaned.rfind(" ", start, end)
            if space_idx > start:
                end = space_idx
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


def ingest_directory(docs_dir: Path, chunk_size: int = 500, overlap: int = 100) -> List[DocumentChunk]:
    """Load all .txt and .pdf files from a directory and return chunked documents."""
    all_chunks: List[DocumentChunk] = []
    for path in sorted(docs_dir.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".txt":
            raw = load_text_file(path)
        elif suffix == ".pdf":
            raw = load_pdf_file(path)
        else:
            continue

        for idx, piece in enumerate(chunk_text(raw, chunk_size=chunk_size, overlap=overlap)):
            all_chunks.append(
                DocumentChunk(
                    chunk_id=f"{path.name}::chunk_{idx}",
                    source=path.name,
                    text=piece,
                )
            )
    return all_chunks
