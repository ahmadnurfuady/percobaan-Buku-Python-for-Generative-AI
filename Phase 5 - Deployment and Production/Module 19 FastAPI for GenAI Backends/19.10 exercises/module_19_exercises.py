"""
19.10 Module 19 Exercises
1. Add a /v1/embed endpoint that accepts a list of texts and returns their embeddings as a list
   of float arrays. Validate that the list has at most 100 items.
2. Implement a ConversationStore backed by SQLite that the RAG and chat endpoints use to persist
   session history. Expose GET /v1/sessions/{session_id} to retrieve a session's full message history.
3. Add Prometheus metrics using prometheus-fastapi-instrumentator: track http_requests_total,
   http_request_duration_seconds, and a custom llm_tokens_total counter. Expose at /metrics.
4. Write integration tests for the streaming endpoint using httpx.AsyncClient and verify that:
   (a) each chunk is valid SSE format, (b) a done event arrives at the end, and
   (c) the total token count in the done event is positive.
"""

if __name__ == "__main__":
    print("Module 19 Exercises ready to implement.")
