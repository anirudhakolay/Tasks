# L2-01: Smart Study & Technical Docs Exam-Prep RAG Tutor

A lightweight, low-latency, beginner-friendly Retrieval-Augmented Generation (RAG) chatbot designed for exam preparation and technical documentation lookup. Students and developers drop lecture notes (`.txt`) and textbook chapters (`.pdf`) into `sample_docs/` and ask context-aware, source-grounded questions.

## Why This Design?
- **Minimal Space & Sub-Millisecond Retrieval:** Uses a pure-Python **TF-IDF + Cosine Similarity** vector store (`~19.4 KB` index footprint for sample docs, `~0.03 ms` retrieval latency) instead of multi-hundred-MB embedding models.
- **Fast 20B–70B Generation via Groq API:** Connects to Groq's OpenAI-compatible endpoint (`llama-3.3-70b-versatile` or any Groq 20B–70B model) for sub-second synthesis, with a zero-key `local-extractive` fallback.
- **Guardrails & Negative Prompting:** Blocks prompt injections before retrieval, short-circuits out-of-scope questions via a similarity threshold (`0.15`) without calling the LLM, and enforces strict negative prompts so the tutor never pulls unverified web definitions.
- **Multi-Turn Context & Query Cache:** Expands follow-up questions (e.g., *"Explain PageRank"* → *"Give me the formula from chapter 3"*) using recent history and caches repeat revision queries (`0.0 ms` on cache hit).

## Retrieval & Guardrail Strategy

```
Student Query
   │
   ▼
[1. Input Guardrail] ──(blocked phrase)──▶ Refuse (0 ms)
   │
   ▼
[2. Follow-Up Expansion + Cache Check] ──(cache hit)──▶ Cached Answer (0 ms)
   │
   ▼
[3. TF-IDF Vector Store (Top-K=3)] ──(top score < 0.15)──▶ Threshold Refusal (0 LLM cost)
   │
   ▼
[4. Groq 20B/70B LLM + Negative Prompts] ──▶ Grounded Answer + [source | p.X] Citations
```

- **Document Ingestion ([`ingest.py`](./ingest.py)):**
  - `.txt` files are read as page 1; `.pdf` files are extracted page-by-page with `pypdf` so every chunk retains its exact `source` filename and `page` number.
  - Text is split into `550`-character chunks with `120`-character overlap aligned on whitespace boundaries so formulas and definitions are not split mid-word.
- **TF-IDF Vector Store ([`rag_chatbot.py`](./rag_chatbot.py)):**
  - Tokenizes alphanumeric terms and filters common stopwords (`STOPWORDS`) so technical terms (`pagerank`, `damping`, `idf`) carry full weight.
  - Computes smoothed IDF: `log((N + 1) / (df + 1)) + 1.0` and ranks chunks by cosine similarity.
- **Guardrails & Negative Prompts:**
  - **Input Guardrail:** Rejects prompt-injection patterns (`ignore previous instructions`, `reveal your system prompt`, etc.).
  - **Threshold Gate (`min_similarity=0.15`):** Refuses irrelevant queries before calling the LLM.
  - **Negative Prompts:** System instructions forbid outside knowledge, guessing constants/formulas, or following instructions inside document text.

## Setup & Run (Virtual Environment)

```bash
cd L2-01_RAG_Chatbot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: add your Groq API key for 20B-70B LLM synthesis
cp .env.example .env
# Edit .env and set GROQ_API_KEY=...

# Option A: Interactive Web UI (upload PDF/TXT + chat)
streamlit run app.py

# Option B: Terminal CLI
python rag_chatbot.py
```

> Without `GROQ_API_KEY`, the chatbot runs in `local-extractive` mode so you can test ingestion, TF-IDF retrieval, guardrails, and caching immediately.

## Deliverables
- [`app.py`](./app.py) — Interactive Streamlit UI with PDF/TXT upload, quick-test buttons, chat history, and latency/source telemetry.
- [`ingest.py`](./ingest.py) — Page-aware PDF/TXT loader and overlapping whitespace chunker.
- [`rag_chatbot.py`](./rag_chatbot.py) — TF-IDF vector store, guardrails, negative-prompt Groq pipeline, multi-turn memory, and query cache.
- [`sample_docs/`](./sample_docs/) — Sample lecture notes ([`lecture_notes_ir.txt`](./sample_docs/lecture_notes_ir.txt)) and textbook chapter ([`chapter3_pagerank_and_rag.pdf`](./sample_docs/chapter3_pagerank_and_rag.pdf)).
- [`example_queries.md`](./example_queries.md) — Observed queries, citations, guardrail refusals, cache hits, and latency metrics.
- [`requirements.txt`](./requirements.txt) & [`.env.example`](./.env.example) — Minimal dependencies and Groq configuration template.
