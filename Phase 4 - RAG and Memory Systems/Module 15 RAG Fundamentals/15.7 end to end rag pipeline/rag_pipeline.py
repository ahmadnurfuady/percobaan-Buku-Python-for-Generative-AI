import os
from openai import OpenAI
from anthropic import Anthropic
from dotenv import load_dotenv

# Import komponen dari poin-poin sebelumnya (didefinisikan mandiri agar langsung runnable)
import re, json, chromadb
from dataclasses import dataclass

load_dotenv()
# Prioritaskan Sumopod -> OpenRouter -> OpenAI default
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
anthropic_client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"]) if os.environ.get("ANTHROPIC_API_KEY") else None

@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int

@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict

def fixed_char_chunk(text: str, doc_id: str, chunk_size: int = 512, overlap: int = 64) -> list[Chunk]:
    chunks, start, idx = [], 0, 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(Chunk(text[start:end], doc_id, idx, start, end))
        idx += 1
        start += chunk_size - overlap
    return chunks

def recursive_split(text: str, doc_id: str, chunk_size: int = 512, overlap: int = 64, separators: list[str] | None = None) -> list[Chunk]:
    if separators is None:
        separators = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]
    def _split(text: str, seps: list[str]) -> list[str]:
        if not seps or len(text) <= chunk_size:
            return [text]
        sep = seps[0]
        parts = text.split(sep) if sep else list(text)
        result, current = [], ""
        for part in parts:
            candidate = (current + sep + part) if current else part
            if len(candidate) > chunk_size and current:
                result.append(current)
                current = part
            else:
                current = candidate
        if current:
            result.append(current)
        final = []
        for chunk in result:
            if len(chunk) > chunk_size:
                final.extend(_split(chunk, seps[1:]))
            else:
                final.append(chunk)
        return final
    raw_chunks = _split(text, separators)
    chunks_with_overlap = []
    for i, chunk in enumerate(raw_chunks):
        if i > 0 and overlap > 0:
            prev = raw_chunks[i - 1]
            suffix = prev[-overlap:] if len(prev) > overlap else prev
            chunk = suffix + chunk
        chunks_with_overlap.append(chunk)
    return [Chunk(c, doc_id, i, 0, len(c)) for i, c in enumerate(chunks_with_overlap)]

def sentence_chunk(text: str, doc_id: str, sentences_per_chunk: int = 5, overlap_sentences: int = 1) -> list[Chunk]:
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip()) if s.strip()]
    chunks, step = [], max(1, sentences_per_chunk - overlap_sentences)
    for i in range(0, len(sentences), step):
        batch = sentences[i : i + sentences_per_chunk]
        text_chunk = " ".join(batch)
        chunks.append(Chunk(text_chunk, doc_id, len(chunks), 0, len(text_chunk)))
    return chunks

def embed_texts(texts: list[str], model: str = default_embed_model) -> list[list[float]]:
    BATCH_SIZE = 100
    all_embeddings = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = openai_client.embeddings.create(model=model, input=batch)
        all_embeddings.extend([e.embedding for e in sorted(response.data, key=lambda x: x.index)])
    return all_embeddings

class RAGIndexer:
    def __init__(self, collection_name: str, persist_dir: str = "/tmp/rag_index"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})
    def index_chunks(self, chunks: list[Chunk], extra_metadata: dict | None = None) -> None:
        new_chunks = [(f"{c.doc_id}_chunk_{c.chunk_index}", c) for c in chunks if not self._collection.get(ids=[f"{c.doc_id}_chunk_{c.chunk_index}"])["ids"]]
        if not new_chunks:
            return
        texts = [c.text for _, c in new_chunks]
        embeddings = embed_texts(texts)
        ids = [cid for cid, _ in new_chunks]
        metadatas = [{"doc_id": c.doc_id, "chunk_index": c.chunk_index, "char_start": c.char_start, "char_end": c.char_end, **(extra_metadata or {})} for _, c in new_chunks]
        self._collection.add(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

class RAGRetriever:
    def __init__(self, collection):
        self._collection = collection
    def retrieve(self, query: str, k: int = 5, metadata_filter: dict | None = None) -> list[RetrievedChunk]:
        q_embedding = embed_texts([query])[0]
        query_kwargs = {"query_embeddings": [q_embedding], "n_results": min(k, self._collection.count()), "include": ["documents", "distances", "metadatas"]}
        if metadata_filter:
            query_kwargs["where"] = metadata_filter
        results = self._collection.query(**query_kwargs)
        chunks = [RetrievedChunk(text, meta.get("doc_id", ""), meta.get("chunk_index", 0), round(1 - (dist / 2), 4), meta) for text, dist, meta in zip(results["documents"][0], results["distances"][0], results["metadatas"][0])]
        return sorted(chunks, key=lambda c: c.score, reverse=True)

@dataclass
class RAGPromptBuilder:
    system_template: str = """You are a helpful assistant. Answer the user's question
using ONLY the provided context. If the context does not contain enough information
to answer, say "I don't have enough information to answer that."
Do not make up facts. Do not use knowledge outside the provided context."""
    max_context_chars: int = 8000
    def build(self, query: str, chunks: list[RetrievedChunk], min_score: float = 0.3) -> tuple[str, str]:
        relevant = [c for c in chunks if c.score >= min_score]
        if not relevant:
            context = "No relevant context found."
        else:
            context_parts, total_chars = [], 0
            for i, chunk in enumerate(relevant):
                block = f"[Source {i+1}: {chunk.doc_id}, chunk {chunk.chunk_index}]\n{chunk.text}"
                if total_chars + len(block) > self.max_context_chars:
                    break
                context_parts.append(block)
                total_chars += len(block)
            context = "\n\n---\n\n".join(context_parts)
        return self.system_template, f"Context:\n{context}\n\n---\nQuestion: {query}"

def llm_rerank(query: str, chunks: list[RetrievedChunk], top_k: int = 3) -> list[RetrievedChunk]:
    if not chunks:
        return []
    candidate_texts = "\n\n".join(f"[Candidate {i+1}]\n{chunk.text}" for i, chunk in enumerate(chunks))
    prompt = f"Score each candidate's relevance to the query on a scale of 0-10.\nReturn ONLY a JSON array of integers, one per candidate, in order.\n\nQuery: {query}\n\nCandidates:\n{candidate_texts}\n\nReturn format: [score1, score2, ...]"
    response = openai_client.chat.completions.create(model=default_llm_model, max_tokens=256, temperature=0, response_format={"type": "json_object"}, messages=[{"role": "system", "content": "Return only valid JSON."}, {"role": "user", "content": prompt}])
    try:
        raw = json.loads(response.choices[0].message.content)
        scores = [float(s) for s in (raw if isinstance(raw, list) else list(raw.values())[0])]
    except Exception:
        return chunks[:top_k]
    scored = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    reranked = []
    for chunk, llm_score in scored[:top_k]:
        chunk.score = llm_score / 10.0
        reranked.append(chunk)
    return reranked

def retrieve_and_rerank(query: str, retriever: "RAGRetriever", first_pass_k: int = 10, final_k: int = 3) -> list[RetrievedChunk]:
    candidates = retriever.retrieve(query, k=first_pass_k)
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k)

class RAGPipeline:
    """
    Complete RAG pipeline: index -> retrieve -> rerank -> generate.
    """
    def __init__(
        self,
        indexer: "RAGIndexer",
        retriever: "RAGRetriever",
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3,
    ):
        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = RAGPromptBuilder()
        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs,
    ) -> None:
        """Chunk, embed, and index a list of documents."""
        all_chunks: list[Chunk] = []
        for text, doc_id in zip(texts, doc_ids):
            if strategy == "fixed":
                chunks = fixed_char_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "sentence":
                chunks = sentence_chunk(text, doc_id, **chunk_kwargs)
            else:
                chunks = recursive_split(text, doc_id, **chunk_kwargs)
            all_chunks.extend(chunks)
        self.indexer.index_chunks(all_chunks)

    def query(
        self,
        question: str,
        metadata_filter: dict | None = None,
        model: str = default_llm_model,
    ) -> dict:
        """Full RAG query: retrieve -> (rerank) -> generate -> return."""
        # 1. Retrieve
        if self.use_reranking:
            chunks = retrieve_and_rerank(
                question, self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k,
            )
        else:
            chunks = self.retriever.retrieve(
                question, k=self.final_k, metadata_filter=metadata_filter
            )

        # 2. Build prompt
        system, user = self.prompt_builder.build(question, chunks)

        # 3. Generate
        if "claude" in model:
            response = anthropic_client.messages.create(
                model=model,
                max_tokens=1024,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            answer = response.content[0].text
        else:
            response = openai_client.chat.completions.create(
                model=model,
                max_tokens=1024,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            answer = response.choices[0].message.content

        return {
            "question": question,
            "answer": answer,
            "sources": [{"doc_id": c.doc_id, "score": c.score} for c in chunks],
            "chunks_used": len(chunks),
        }

if __name__ == "__main__":
    idx = RAGIndexer("pipeline_demo")
    ret = RAGRetriever(idx._collection)
    pipeline = RAGPipeline(idx, ret, use_reranking=False)
    pipeline.add_documents(
        ["RAG combines retrieval with generation to reduce hallucinations."],
        ["intro_rag"]
    )
    res = pipeline.query("What does RAG combine?", model=default_llm_model)
    print("Answer:", res["answer"])
    print("Sources:", res["sources"])
