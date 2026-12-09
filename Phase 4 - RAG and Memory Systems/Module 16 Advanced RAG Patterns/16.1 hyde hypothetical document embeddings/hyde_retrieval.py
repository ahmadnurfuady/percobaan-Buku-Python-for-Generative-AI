import os
from dataclasses import dataclass
from openai import OpenAI
import numpy as np
from dotenv import load_dotenv

load_dotenv()

if os.environ.get("SUMOPOD_API_KEY"):
    api_key = os.environ["SUMOPOD_API_KEY"]
    base_url = os.environ.get("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
    default_llm_model = os.environ.get("SUMOPOD_LLM_MODEL", "deepseek-v4-flash")
    default_embed_model = os.environ.get("SUMOPOD_EMBED_MODEL", "text-embedding-3-large")
elif os.environ.get("OPENROUTER_API_KEY"):
    api_key = os.environ["OPENROUTER_API_KEY"]
    base_url = "https://openrouter.ai/api/v1"
    default_llm_model = "openai/gpt-4o-mini"
    default_embed_model = "nvidia/llama-nemotron-embed-vl-1b-v2:free"
else:
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = None
    default_llm_model = "gpt-4o-mini"
    default_embed_model = "text-embedding-3-small"

openai_client = OpenAI(api_key=api_key, base_url=base_url)

@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict

def embed_texts(texts: list[str], model: str = default_embed_model) -> list[list[float]]:
    response = openai_client.embeddings.create(model=model, input=texts)
    return [e.embedding for e in sorted(response.data, key=lambda x: x.index)]

def generate_hypothetical_document(query: str) -> str:
    """
    Ask the LLM to write a short passage that WOULD answer this query.
    This passage is then used for retrieval instead of the query itself.
    """
    response = openai_client.chat.completions.create(
        model=default_llm_model,
        max_tokens=300,
        messages=[
            {
                "role": "system",
                "content": """Write a short, factual passage (3-5 sentences) that would directly answer
the given question. Write as if you are the ideal document that should be retrieved.
Be specific and informative. Do not say 'this passage' - just write the content.""",
            },
            {"role": "user", "content": f"Question: {query}"},
        ],
    )
    return response.choices[0].message.content

def hyde_retrieve(
    query: str,
    retriever: "RAGRetriever",
    k: int = 5,
    use_both: bool = True,
) -> list["RetrievedChunk"]:
    """
    HyDE retrieval:
    1. Generate a hypothetical answer document
    2. Embed the hypothesis
    3. Retrieve using the hypothesis embedding
    If use_both=True, also retrieve with the original query and merge results.
    """
    # Generate hypothesis
    hypothesis = generate_hypothetical_document(query)
    print(f"Hypothesis: {hypothesis[:100]}...")

    # Embed hypothesis for retrieval
    h_embedding = embed_texts([hypothesis])[0]
    q_embedding = embed_texts([query])[0]

    # Retrieve with hypothesis embedding
    h_results = retriever._collection.query(
        query_embeddings=[h_embedding], n_results=k,
        include=["documents", "distances", "metadatas"]
    )

    chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    for text, dist, meta in zip(
        h_results["documents"][0],
        h_results["distances"][0],
        h_results["metadatas"][0],
    ):
        chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            chunks.append(RetrievedChunk(
                text=text, doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(1 - dist / 2, 4), metadata=meta,
            ))

    if use_both:
        # Also retrieve with original query and add unique results
        q_results = retriever._collection.query(
            query_embeddings=[q_embedding], n_results=k,
            include=["documents", "distances", "metadatas"]
        )
        for text, dist, meta in zip(
            q_results["documents"][0],
            q_results["distances"][0],
            q_results["metadatas"][0],
        ):
            chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                chunks.append(RetrievedChunk(
                    text=text, doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(1 - dist / 2, 4), metadata=meta,
                ))

    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]

if __name__ == "__main__":
    print("HyDE module loaded. Call generate_hypothetical_document(query) or hyde_retrieve(query, retriever).")
