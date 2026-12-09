"""
16.7 Module 16 Exercises
1. Implement HyDE on your RAG pipeline from Module 15. Compare retrieval Precision@3
   with and without HyDE on 10 test queries. Which query types benefit most from HyDE?
2. Build a complete self-query system: define a schema for 5 metadata fields, generate 15 test queries
   that mix semantic search with filters, parse all 15 with your LLM, and verify the extracted filters are correct.
3. Implement RRF to merge results from: (a) BM25 retrieval, (b) dense retrieval with text-embedding-3-small,
   and (c) HyDE retrieval. Compare RRF against each individual method using Precision@3.
4. Build a RAGEvalDashboard that runs the evaluation framework from section 16.6 on 20 test cases,
   saves results to CSV, and prints a report table showing per-question scores and aggregate statistics.
"""

if __name__ == "__main__":
    print("Module 16 Exercises ready to implement.")
