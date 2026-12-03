"""Retrieval-Augmented Generation (RAG) Chatbot for L2-01."""

import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from ingest import DocumentChunk, ingest_directory


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class LocalVectorStore:
    """Lightweight TF-IDF cosine-similarity vector store (zero external deps)."""

    def __init__(self) -> None:
        self.chunks: List[DocumentChunk] = []
        self.idf: Dict[str, float] = {}
        self.vectors: List[Dict[str, float]] = []

    def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        self.chunks = chunks
        doc_freq: Counter[str] = Counter()
        tokenized_docs = [_tokenize(c.text) for c in chunks]
        for tokens in tokenized_docs:
            for term in set(tokens):
                doc_freq[term] += 1

        n_docs = max(len(chunks), 1)
        self.idf = {
            term: math.log((n_docs + 1) / (df + 1)) + 1.0
            for term, df in doc_freq.items()
        }
        self.vectors = [self._embed(tokens) for tokens in tokenized_docs]

    def _embed(self, tokens: List[str]) -> Dict[str, float]:
        tf = Counter(tokens)
        total = max(len(tokens), 1)
        return {
            term: (count / total) * self.idf.get(term, 1.0)
            for term, count in tf.items()
        }

    @staticmethod
    def _cosine(v1: Dict[str, float], v2: Dict[str, float]) -> float:
        if not v1 or not v2:
            return 0.0
        dot = sum(val * v2.get(k, 0.0) for k, val in v1.items())
        norm1 = math.sqrt(sum(val * val for val in v1.values()))
        norm2 = math.sqrt(sum(val * val for val in v2.values()))
        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        return dot / (norm1 * norm2)

    def query(self, query_text: str, top_k: int = 3) -> List[Tuple[DocumentChunk, float]]:
        q_vec = self._embed(_tokenize(query_text))
        scored = [
            (chunk, self._cosine(q_vec, vec))
            for chunk, vec in zip(self.chunks, self.vectors)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


class RAGChatbot:
    """RAG pipeline combining document retrieval with LLM generation."""

    def __init__(self, docs_dir: Path, use_chroma: bool = False) -> None:
        self.chunks = ingest_directory(docs_dir)
        self.use_chroma = use_chroma
        self.local_store = LocalVectorStore()
        self.chroma_collection = None

        if use_chroma:
            try:
                import chromadb

                client = chromadb.Client()
                self.chroma_collection = client.get_or_create_collection("os3_rag_docs")
                if self.chunks:
                    self.chroma_collection.upsert(
                        ids=[c.chunk_id for c in self.chunks],
                        documents=[c.text for c in self.chunks],
                        metadatas=[{"source": c.source} for c in self.chunks],
                    )
            except Exception:
                self.use_chroma = False

        if not self.use_chroma:
            self.local_store.add_chunks(self.chunks)

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[DocumentChunk, float]]:
        if self.use_chroma and self.chroma_collection is not None:
            res = self.chroma_collection.query(query_texts=[query], n_results=top_k)
            docs = res.get("documents", [[]])[0]
            metas = res.get("metadatas", [[]])[0]
            ids = res.get("ids", [[]])[0]
            dists = res.get("distances", [[]])[0]
            return [
                (
                    DocumentChunk(chunk_id=cid, source=meta["source"], text=doc),
                    round(1.0 / (1.0 + dist), 4),
                )
                for cid, meta, doc, dist in zip(ids, metas, docs, dists)
            ]
        return self.local_store.query(query, top_k=top_k)

    def answer(self, query: str, top_k: int = 3) -> Dict[str, object]:
        retrieved = self.retrieve(query, top_k=top_k)
        context_blocks = [
            f"[{chunk.source} | score={score:.3f}] {chunk.text}"
            for chunk, score in retrieved
        ]
        context = "\n\n".join(context_blocks)

        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            try:
                from openai import OpenAI

                client = OpenAI(api_key=api_key)
                completion = client.chat.completions.create(
                    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    temperature=0.2,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Answer the user's question using ONLY the provided context. "
                                "Cite the source filename. If the answer is not in the context, say so."
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Context:\n{context}\n\nQuestion: {query}",
                        },
                    ],
                )
                answer_text = completion.choices[0].message.content or ""
                mode = "openai"
            except Exception as exc:
                answer_text = f"[Fallback due to API error: {exc}]\nMost relevant context:\n{retrieved[0][0].text if retrieved else 'No context found.'}"
                mode = "fallback"
        else:
            top_text = retrieved[0][0].text if retrieved else "No matching documents found."
            top_src = retrieved[0][0].source if retrieved else "N/A"
            answer_text = f"(Local Extractive Mode - set OPENAI_API_KEY for generative synthesis)\nBased on {top_src}: {top_text}"
            mode = "local-extractive"

        return {
            "query": query,
            "mode": mode,
            "answer": answer_text,
            "sources": [
                {"chunk_id": c.chunk_id, "source": c.source, "score": round(s, 4)}
                for c, s in retrieved
            ],
        }


def main() -> None:
    docs_dir = Path(__file__).parent / "sample_docs"
    bot = RAGChatbot(docs_dir=docs_dir, use_chroma=False)
    print(f"Indexed {len(bot.chunks)} chunks from {docs_dir}.")
    print("Type a question (or 'exit' to quit):\n")
    while True:
        try:
            query = input("You: ").strip()
        except EOFError:
            break
        if not query or query.lower() in {"exit", "quit"}:
            break
        result = bot.answer(query)
        print(f"\nAssistant ({result['mode']}):\n{result['answer']}")
        print(f"Sources: {result['sources']}\n")


if __name__ == "__main__":
    main()
