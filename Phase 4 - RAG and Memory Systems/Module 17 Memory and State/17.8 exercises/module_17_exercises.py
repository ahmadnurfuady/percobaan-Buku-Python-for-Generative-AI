"""
17.8 Module 17 Exercises
1. Build a HybridMemory class that combines WindowMemory (for recency) and VectorMemory
   (for long-term relevance). When building the context for an LLM call, merge the recent window
   with the top-3 semantically relevant past turns, deduplicating any overlap.
2. Implement automatic entity extraction in the conversation loop: after each assistant response,
   run EntityMemory.extract_and_update on the full exchange, then inject the updated entity context
   into the next system prompt.
3. Extend PersistentSession with a search_history(query: str) -> list[dict] method that embeds
   the query and finds the most relevant past messages using cosine similarity computed in Python
   (no additional vector DB needed).
4. Build a multi-user memory system: a MemoryManager class that routes to the correct PersistentSession
   by user_id, enforces a maximum history size per user (deleting oldest messages when exceeded),
   and supports export_session(user_id) -> JSON.
"""

if __name__ == "__main__":
    print("Module 17 Exercises ready to implement.")
