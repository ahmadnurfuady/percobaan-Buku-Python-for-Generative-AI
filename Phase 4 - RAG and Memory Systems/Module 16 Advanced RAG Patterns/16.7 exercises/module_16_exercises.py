# 16.7 Module 16 Exercises
import csv
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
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


# ----------------------------------------------------------------------
# Exercise 1: HyDE vs Standard Retrieval Precision@3
# ----------------------------------------------------------------------
def generate_hypothesis(query: str) -> str:
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=150,
        messages=[
            {"role": "system", "content": "Write a short 2-3 sentence factual passage that directly answers the question."},
            {"role": "user", "content": query},
        ],
    )
    return resp.choices[0].message.content.strip()


def compare_hyde_precision(corpus: list[dict], queries: list[dict]) -> dict:
    chroma = chromadb.Client()
    col = chroma.get_or_create_collection("hyde_eval", metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[d["id"] for d in corpus],
        documents=[d["text"] for d in corpus],
        embeddings=embed_texts([d["text"] for d in corpus]),
    )
    std_hits, hyde_hits = [], []
    for item in queries:
        q_emb = embed_texts([item["query"]])[0]
        h_emb = embed_texts([generate_hypothesis(item["query"])])[0]
        r_std = col.query(query_embeddings=[q_emb], n_results=min(3, len(corpus)))["ids"][0]
        r_hyde = col.query(query_embeddings=[h_emb], n_results=min(3, len(corpus)))["ids"][0]
        std_hits.append(1.0 if item["expected_id"] in r_std else 0.0)
        hyde_hits.append(1.0 if item["expected_id"] in r_hyde else 0.0)
    return {
        "standard_hit_at_3": round(sum(std_hits) / len(std_hits), 3),
        "hyde_hit_at_3": round(sum(hyde_hits) / len(hyde_hits), 3),
    }


# ----------------------------------------------------------------------
# Exercise 2: Self-Query System with 5 Metadata Fields
# ----------------------------------------------------------------------
SCHEMA_FIELDS = {
    "category": "tutorial | reference | benchmark | case_study",
    "year": "integer publication year (e.g., 2024, 2025)",
    "language": "python | javascript | rust | go",
    "difficulty": "beginner | intermediate | advanced",
    "author": "author name string",
}


def parse_self_query(query: str) -> dict:
    fields_txt = "\n".join(f"- {k}: {v}" for k, v in SCHEMA_FIELDS.items())
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": f"Extract semantic_query and metadata filters from the query.\nFields:\n{fields_txt}\nReturn JSON: {{\"semantic_query\": str, \"filters\": [{{\"field\": str, \"op\": \"eq|gte|lte\", \"value\": any}}]}}",
            },
            {"role": "user", "content": query},
        ],
    )
    return json.loads(resp.choices[0].message.content)


# ----------------------------------------------------------------------
# Exercise 3: RRF Merging BM25 + Dense + HyDE
# ----------------------------------------------------------------------
def bm25_rank(query: str, corpus: list[dict], k1: float = 1.5, b: float = 0.75) -> list[str]:
    tok = lambda s: re.findall(r"\b\w+\b", s.lower())
    docs_tokens = [tok(d["text"]) for d in corpus]
    avgdl = sum(len(dt) for dt in docs_tokens) / max(len(docs_tokens), 1)
    df = Counter(t for dt in docs_tokens for t in set(dt))
    N = len(corpus)
    q_terms = tok(query)
    scored = []
    for doc, dt in zip(corpus, docs_tokens):
        tf = Counter(dt)
        score = 0.0
        for term in q_terms:
            if term in df:
                idf = math.log((N - df[term] + 0.5) / (df[term] + 0.5) + 1)
                freq = tf[term]
                score += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * len(dt) / avgdl))
        scored.append((doc["id"], score))
    return [doc_id for doc_id, _ in sorted(scored, key=lambda x: x[1], reverse=True)]


def rrf_three_way(query: str, corpus: list[dict], top_k: int = 3, rrf_k: int = 60) -> list[tuple[str, float]]:
    chroma = chromadb.Client()
    col = chroma.get_or_create_collection("rrf_3way", metadata={"hnsw:space": "cosine"})
    if col.count() == 0:
        col.add(
            ids=[d["id"] for d in corpus],
            documents=[d["text"] for d in corpus],
            embeddings=embed_texts([d["text"] for d in corpus]),
        )
    bm25_ids = bm25_rank(query, corpus)[:top_k]
    dense_ids = col.query(query_embeddings=[embed_texts([query])[0]], n_results=top_k)["ids"][0]
    hyde_ids = col.query(query_embeddings=[embed_texts([generate_hypothesis(query)])[0]], n_results=top_k)["ids"][0]

    rrf_scores: dict[str, float] = defaultdict(float)
    for ranking in (bm25_ids, dense_ids, hyde_ids):
        for rank, doc_id in enumerate(ranking, start=1):
            rrf_scores[doc_id] += 1.0 / (rrf_k + rank)
    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]


# ----------------------------------------------------------------------
# Exercise 4: RAGEvalDashboard (Eval + CSV Export + Report Table)
# ----------------------------------------------------------------------
class RAGEvalDashboard:
    def _judge(self, metric: str, prompt: str) -> float:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": f'Score {metric} from 0.0 to 1.0. Return JSON: {{"score": float}}'},
                {"role": "user", "content": prompt},
            ],
        )
        return float(json.loads(resp.choices[0].message.content).get("score", 0.0))

    def run(self, cases: list[dict], csv_path: str) -> list[dict]:
        rows = []
        for c in cases:
            f_score = self._judge("faithfulness", f"Context: {c['context']}\nAnswer: {c['answer']}")
            r_score = self._judge("answer_relevance", f"Question: {c['question']}\nAnswer: {c['answer']}")
            c_score = self._judge("context_recall", f"Ground truth: {c['ground_truth']}\nContext: {c['context']}")
            rows.append({
                "question": c["question"],
                "faithfulness": round(f_score, 3),
                "answer_relevance": round(r_score, 3),
                "context_recall": round(c_score, 3),
            })
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["question", "faithfulness", "answer_relevance", "context_recall"])
            writer.writeheader()
            writer.writerows(rows)
        return rows


if __name__ == "__main__":
    corpus = [
        {"id": "d1", "text": "HyDE generates a hypothetical answer document and embeds it for retrieval."},
        {"id": "d2", "text": "Reciprocal Rank Fusion combines ranked lists from BM25 and dense search."},
        {"id": "d3", "text": "Self-querying extracts structured metadata filters from natural language."},
    ]
    print("=== Exercise 1: HyDE vs Standard ===")
    print(compare_hyde_precision(corpus, [{"query": "How does HyDE improve search?", "expected_id": "d1"}]))

    print("\n=== Exercise 2: Self-Query System ===")
    print(parse_self_query("Advanced Python tutorials on RAG from 2025 by Alice"))

    print("\n=== Exercise 3: 3-Way RRF (BM25 + Dense + HyDE) ===")
    print(rrf_three_way("combining bm25 and dense search", corpus, top_k=2))

    print("\n=== Exercise 4: RAGEvalDashboard ===")
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        csv_out = tmp.name
    dash = RAGEvalDashboard()
    rows = dash.run(
        [{
            "question": "What is RRF?",
            "context": "Reciprocal Rank Fusion merges multiple ranked retrieval lists.",
            "answer": "RRF merges multiple ranked retrieval lists.",
            "ground_truth": "RRF combines ranked lists.",
        }],
        csv_out,
    )
    print("Saved CSV:", csv_out)
    print(rows)
    Path(csv_out).unlink(missing_ok=True)
