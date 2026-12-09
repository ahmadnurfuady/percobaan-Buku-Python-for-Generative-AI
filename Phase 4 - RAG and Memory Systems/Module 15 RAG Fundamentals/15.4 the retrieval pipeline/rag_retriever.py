import os
from dataclasses import dataclass
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
# Prioritaskan Sumopod -> OpenRouter -> OpenAI default
if os.environ.get("SUMOPOD_API_KEY"):
    api_key = os.environ["SUMOPOD_API_KEY"]
    base_url = os.environ.get("SUMOPOD_BASE_URL", "https://ai.sumopod.com/v1")
    default_embed_model = os.environ.get("SUMOPOD_EMBED_MODEL", "text-embedding-3-large")
elif os.environ.get("OPENROUTER_API_KEY"):
    api_key = os.environ["OPENROUTER_API_KEY"]
    base_url = "https://openrouter.ai/api/v1"
    default_embed_model = "nvidia/llama-nemotron-embed-vl-1b-v2:free"
else:
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = None
    default_embed_model = "text-embedding-3-small"

openai_client = OpenAI(api_key=api_key, base_url=base_url)

def embed_texts(texts: list[str], model: str = default_embed_model) -> list[list[float]]:
    BATCH_SIZE = 100
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = openai_client.embeddings.create(model=model, input=batch)
        batch_embeddings = [e.embedding for e in sorted(response.data, key=lambda x: x.index)]
        all_embeddings.extend(batch_embeddings)
    return all_embeddings

@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict

class RAGRetriever:
    """
    Retrieves relevant chunks from a ChromaDB collection.
    Supports semantic search and metadata pre-filtering.
    """
    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return the top-k most relevant chunks."""
        q_embedding = embed_texts([query])[0]
        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, self._collection.count()),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        results = self._collection.query(**query_kwargs)
        chunks = []
        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            similarity = 1 - (dist / 2)
            chunks.append(RetrievedChunk(
                text=text,
                doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(similarity, 4),
                metadata=meta,
            ))
        return sorted(chunks, key=lambda c: c.score, reverse=True)

if __name__ == "__main__":
    import chromadb
    client = chromadb.PersistentClient(path="/tmp/rag_index")
    col = client.get_or_create_collection("demo_collection", metadata={"hnsw:space": "cosine"})
    if col.count() > 0:
        retriever = RAGRetriever(col)
        hits = retriever.retrieve("How does RAG connect LLMs?", k=2)
        for h in hits:
            print(f"[{h.score}] ({h.doc_id}) {h.text}")
    else:
        print("Collection empty. Run poin_15_3/rag_indexer.py first.")
