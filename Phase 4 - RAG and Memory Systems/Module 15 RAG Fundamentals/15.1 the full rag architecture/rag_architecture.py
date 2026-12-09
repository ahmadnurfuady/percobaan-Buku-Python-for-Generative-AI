"""
15.1 The Full RAG Architecture
RAG has three distinct stages, and problems in each stage degrade the final
answer in different ways.

┌────────────────────────────────────────────────────────────┐
│ INDEXING (offline)                                         │
│ Raw documents -> Chunk -> Embed -> Store in vector database│
└────────────────────────────────────────────────────────────┘
                              ↓
┌────────────────────────────────────────────────────────────┐
│ RETRIEVAL (online)                                         │
│ Query -> Embed query -> Search -> Rerank -> Select top-k   │
└────────────────────────────────────────────────────────────┘
                              ↓
┌────────────────────────────────────────────────────────────┐
│ GENERATION (online)                                        │
│ [System + Retrieved context + Query] -> LLM -> Answer      │
└────────────────────────────────────────────────────────────┘

The most common failure modes are:
- Retrieval failure: the right document is not returned
- Context too long: too many retrieved chunks overflow the context window
- Hallucination: the LLM ignores the retrieved context
- Stale index: the vector store has not been updated with new documents
"""

if __name__ == "__main__":
    print("15.1 The Full RAG Architecture: Indexing -> Retrieval -> Generation")
