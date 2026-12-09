"""
20.8 Module 20 Exercises
1. Integrate the Tracer from section 20.3 into the FastAPI RAG endpoint from Module 19.
   Every request should produce a trace with separate spans for embedding, retrieval, reranking,
   and generation. Log all spans as JSON.
2. Build an automated nightly evaluation job: a Python script that loads 50 stored conversation
   pairs from SQLite, runs the full eval suite (faithfulness, answer relevance, hallucination),
   saves results to a dated JSON file, and sends a Slack webhook notification if any score drops below 0.75.
3. Implement a HallucinationMonitor that: (a) samples 10% of all production responses randomly,
   (b) runs eval_hallucination on each sample, (c) stores results in SQLite, and (d) exposes a
   GET /monitoring/hallucination-rate endpoint returning the 7-day rolling rate.
4. Build a complete cost attribution system: instrument every LLM call to record model,
   input tokens, output tokens, and session ID. Expose a GET /analytics/cost?session_id=X
   endpoint returning total cost for that session, and a GET /analytics/cost/daily returning
   per-day totals for the last 30 days.
"""

if __name__ == "__main__":
    print("Module 20 Exercises ready to implement.")
