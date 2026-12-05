"""Simple PDF and TXT document ingestion + chunking for the Exam-Prep RAG Tutor."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple


@dataclass
class DocumentChunk:
    """One small piece of text from a study file, with source and page metadata."""

    chunk_id: str
    source: str
    page: int
    text: str


def load_text_pages(path: Path) -> List[Tuple[int, str]]:
    """Read a .txt file as a single page (page 1)."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [(1, text)]


def load_pdf_pages(path: Path) -> List[Tuple[int, str]]:
    """Extract text page-by-page from a .pdf file using pypdf."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: List[Tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        if extracted.strip():
            pages.append((page_num, extracted))
    return pages


def chunk_text(text: str, chunk_size: int = 550, overlap: int = 120) -> List[str]:
    """Split text into overlapping chunks without cutting words in half."""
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


def ingest_directory(
    docs_dir: Path, chunk_size: int = 550, overlap: int = 120
) -> List[DocumentChunk]:
    """Load all .txt and .pdf files in a folder and return DocumentChunk objects."""
    all_chunks: List[DocumentChunk] = []

    for path in sorted(docs_dir.iterdir()):
        if not path.is_file():
            continue

        suffix = path.suffix.lower()
        if suffix == ".txt":
            pages = load_text_pages(path)
        elif suffix == ".pdf":
            pages = load_pdf_pages(path)
        else:
            continue

        chunk_counter = 0
        for page_num, page_text in pages:
            for piece in chunk_text(page_text, chunk_size=chunk_size, overlap=overlap):
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=f"{path.name}::p{page_num}_c{chunk_counter}",
                        source=path.name,
                        page=page_num,
                        text=piece,
                    )
                )
                chunk_counter += 1

    return all_chunks
