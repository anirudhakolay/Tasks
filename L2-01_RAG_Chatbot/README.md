# L2-01: Retrieval-Augmented Generation (RAG) Chatbot

## Overview
A modular Python RAG chatbot that ingests `.txt` and `.pdf` documents, chunks them with overlap, indexes them in a vector store (ChromaDB or built-in TF-IDF cosine-similarity fallback), and generates context-aware answers grounded in retrieved chunks.

## Retrieval Strategy
- **Chunking**: 500-character chunks with 100-character overlap, aligned on whitespace boundaries so sentences are not cut mid-word.
- **Vector Store**:
  - **Primary**: ChromaDB (`use_chroma=True`) for dense semantic vector search.
  - **Fallback**: `LocalVectorStore` using TF-IDF + cosine similarity (runs with zero external dependencies or API keys).
- **Generation**: Uses OpenAI `gpt-4o-mini` when `OPENAI_API_KEY` is set, with a strict system prompt to ground answers in retrieved context and cite source filenames.

## Setup & Run
```bash
cd L2-01_RAG_Chatbot
pip install -r requirements.txt
# Optional: set OPENAI_API_KEY for generative synthesis
python rag_chatbot.py
```

## Deliverables
- [`ingest.py`](./ingest.py) — PDF/TXT ingestion and overlapping chunker.
- [`rag_chatbot.py`](./rag_chatbot.py) — Vector store + retrieval + generation pipeline.
- [`sample_docs/`](./sample_docs/) — Sample policy and FAQ documents.
- [`example_queries.md`](./example_queries.md) — Sample queries and outputs.
