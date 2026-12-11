# 15.8 Module 15 Exercises
import argparse
import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

if os.environ.get("SUMOPOD_API_KEY"):
    _api_key = os.environ["SUMOPOD_API_KEY"]
    _base_url = os.environ.get("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
    LLM_MODEL = os.environ.get("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")
    EMBED_MODEL = os.environ.get("SUMOPOD_EMBED_MODEL", "text-embedding-3-large")
elif os.environ.get("OPENROUTER_API_KEY"):
    _api_key = os.environ["OPENROUTER_API_KEY"]
    _base_url = "https://openrouter.ai/api/v1"
    LLM_MODEL = "openai/gpt-4o-mini"
    EMBED_MODEL = "nvidia/llama-nemotron-embed-vl-1b-v2:free"
else:
    _api_key = os.environ.get("OPENAI_API_KEY")
    _base_url = None
    LLM_MODEL = "gpt-4o-mini"
    EMBED_MODEL = "text-embedding-3-small"

client = OpenAI(api_key=_api_key, base_url=_base_url)


def embed_texts(texts: list[str]) -> list[list[float]]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


def chunk_text(text: str, strategy: str = "recursive", chunk_size: int = 400, overlap: int = 50) -> list[str]:
    if strategy == "fixed":
        step = max(1, chunk_size - overlap)
        return [text[i : i + chunk_size] for i in range(0, len(text), step)]
    # recursive
    seps = ["\n\n", "\n", ". ", " ", ""]
    def _split(t: str, s_list: list[str]) -> list[str]:
        if not s_list or len(t) <= chunk_size:
            return [t]
        sep = s_list[0]
        parts = t.split(sep) if sep else list(t)
        res, cur = [], ""
        for p in parts:
            cand = (cur + sep + p) if cur else p
            if len(cand) > chunk_size and cur:
                res.append(cur)
                cur = p
            else:
                cur = cand
        if cur:
            res.append(cur)
        out = []
        for c in res:
            out.extend(_split(c, s_list[1:]) if len(c) > chunk_size else [c])
        return out
    return _split(text, seps)


# ----------------------------------------------------------------------
# Exercise 1: Document Ingestion CLI
# ----------------------------------------------------------------------
def ingest_directory(
    input_dir: str,
    collection_name: str = "cli_docs",
    chunk_strategy: str = "recursive",
    chunk_size: int = 400,
    overlap: int = 50,
    chroma_client=None,
) -> int:
    chroma = chroma_client or chromadb.Client()
    col = chroma.get_or_create_collection(collection_name, metadata={"hnsw:space": "cosine"})
    files = list(Path(input_dir).rglob("*.txt")) + list(Path(input_dir).rglob("*.md"))
    all_chunks, all_ids, all_metas = [], [], []
    for f in files:
        content = f.read_text(encoding="utf-8", errors="ignore")
        chunks = chunk_text(content, strategy=chunk_strategy, chunk_size=chunk_size, overlap=overlap)
        for idx, ch in enumerate(chunks):
            if ch.strip():
                all_chunks.append(ch)
                all_ids.append(f"{f.name}_{idx}")
                all_metas.append({"source": f.name, "chunk_index": idx})
    if not all_chunks:
        return 0
    embeddings = embed_texts(all_chunks)
    col.add(ids=all_ids, documents=all_chunks, embeddings=embeddings, metadatas=all_metas)
    return len(all_chunks)


# ----------------------------------------------------------------------
# Exercise 2: ChunkQualityScorer
# ----------------------------------------------------------------------
class ChunkQualityScorer:
    """Rate chunks on sentence length, vocabulary richness, and complete-sentence ending."""

    def score(self, chunk: str) -> dict:
        words = re.findall(r"\b\w+\b", chunk.lower())
        sentences = [s.strip() for s in re.split(r"[.!?]+", chunk) if s.strip()]
        avg_sent_len = (len(words) / len(sentences)) if sentences else 0.0
        vocab_richness = (len(set(words)) / len(words)) if words else 0.0
        ends_cleanly = chunk.rstrip().endswith((".", "!", "?"))

        len_score = min(avg_sent_len / 15.0, 1.0)
        end_score = 1.0 if ends_cleanly else 0.4
        total = round(0.4 * vocab_richness + 0.3 * len_score + 0.3 * end_score, 4)
        return {
            "score": total,
            "avg_sentence_len": round(avg_sent_len, 2),
            "vocab_richness": round(vocab_richness, 3),
            "ends_cleanly": ends_cleanly,
        }

    def filter_chunks(self, chunks: list[str], threshold: float = 0.5) -> list[str]:
        return [c for c in chunks if self.score(c)["score"] >= threshold]


# ----------------------------------------------------------------------
# Exercise 3: Compare Chunk Sizes (256, 512, 1024) on Precision@3
# ----------------------------------------------------------------------
def compare_chunk_sizes(corpus: list[dict], qa_pairs: list[dict], sizes=(256, 512, 1024)) -> dict:
    chroma = chromadb.Client()
    report = {}
    for size in sizes:
        col = chroma.get_or_create_collection(f"size_{size}", metadata={"hnsw:space": "cosine"})
        docs, ids, metas = [], [], []
        for item in corpus:
            for i, ch in enumerate(chunk_text(item["text"], "recursive", chunk_size=size, overlap=32)):
                docs.append(ch)
                ids.append(f"{item['doc_id']}_{size}_{i}")
                metas.append({"doc_id": item["doc_id"]})
        col.add(ids=ids, documents=docs, embeddings=embed_texts(docs), metadatas=metas)

        q_embs = embed_texts([qa["query"] for qa in qa_pairs])
        precisions = []
        for qa, qe in zip(qa_pairs, q_embs):
            res = col.query(query_embeddings=[qe], n_results=min(3, len(docs)), include=["metadatas"])
            retrieved_docs = [m["doc_id"] for m in res["metadatas"][0]]
            hits = sum(1 for d in retrieved_docs if d == qa["expected_doc"])
            precisions.append(hits / 3.0)
        report[size] = round(sum(precisions) / len(precisions), 4)
    return report


# ----------------------------------------------------------------------
# Exercise 4: Query Expansion + Reciprocal Rank Fusion
# ----------------------------------------------------------------------
def expand_query(query: str) -> list[str]:
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.3,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": 'Generate 3 semantically different paraphrases. Return JSON: {"paraphrases": ["...", "...", "..."]}'},
            {"role": "user", "content": query},
        ],
    )
    data = json.loads(resp.choices[0].message.content)
    return [query] + data.get("paraphrases", [])[:3]


def query_expansion_rrf(query: str, collection, k: int = 3, rrf_k: int = 60) -> list[tuple[str, float]]:
    queries = expand_query(query)
    q_embs = embed_texts(queries)
    scores: dict[str, float] = defaultdict(float)
    for qe in q_embs:
        res = collection.query(query_embeddings=[qe], n_results=min(5, collection.count()), include=["documents"])
        for rank, doc in enumerate(res["documents"][0], start=1):
            scores[doc] += 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Module 15 Ingestion CLI & Exercises")
    parser.add_argument("--input-dir", type=str, default=None)
    parser.add_argument("--chunk-strategy", type=str, default="recursive")
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=50)
    args = parser.parse_args()

    if args.input_dir:
        n = ingest_directory(args.input_dir, "cli_docs", args.chunk_strategy, args.chunk_size, args.overlap)
        print(f"Indexed {n} chunks from {args.input_dir}")
    else:
        print("=== Exercise 1: Document Ingestion CLI ===")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "rag.md").write_text("RAG combines vector retrieval with LLM generation to ground answers in facts.", encoding="utf-8")
            (Path(tmp) / "chroma.txt").write_text("ChromaDB stores vector embeddings and supports cosine similarity search.", encoding="utf-8")
            chroma = chromadb.Client()
            n = ingest_directory(tmp, "demo_ex1", "recursive", 400, 50, chroma_client=chroma)
            print(f"Ingested {n} chunks into 'demo_ex1'")

        print("\n=== Exercise 2: ChunkQualityScorer ===")
        scorer = ChunkQualityScorer()
        samples = [
            "Retrieval-Augmented Generation improves factual accuracy by grounding LLM outputs in verified external documents.",
            "incomplete fragment without punctuation or",
        ]
        for s in samples:
            print(s[:50], "->", scorer.score(s))
        print("Filtered count:", len(scorer.filter_chunks(samples, threshold=0.5)))

        print("\n=== Exercise 3: Chunk Size Comparison (Precision@3) ===")
        corpus = [
            {"doc_id": "d1", "text": "RAG connects LLMs to external knowledge bases using embeddings and vector search."},
            {"doc_id": "d2", "text": "Fine-tuning updates model weights using curated task-specific training datasets."},
            {"doc_id": "d3", "text": "ChromaDB is a local open-source vector database for storing embeddings."},
            {"doc_id": "d4", "text": "BM25 is a sparse keyword-based ranking algorithm used in hybrid search."},
            {"doc_id": "d5", "text": "Reranking refines top-k retrieved chunks using an LLM or cross-encoder."},
        ]
        qa_pairs = [
            {"query": "How does RAG ground LLM answers?", "expected_doc": "d1"},
            {"query": "What updates model weights?", "expected_doc": "d2"},
            {"query": "Which database stores embeddings locally?", "expected_doc": "d3"},
        ]
        print("Precision@3 by size:", compare_chunk_sizes(corpus, qa_pairs, sizes=(256, 512, 1024)))

        print("\n=== Exercise 4: Query Expansion + RRF ===")
        col = chroma.get_collection("demo_ex1")
        for doc, rrf_score in query_expansion_rrf("How does RAG work?", col, k=2):
            print(f"  [{rrf_score:.4f}] {doc}")
