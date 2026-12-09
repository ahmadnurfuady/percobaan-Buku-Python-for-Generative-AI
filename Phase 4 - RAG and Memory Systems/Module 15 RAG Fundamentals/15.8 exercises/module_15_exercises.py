"""
15.8 Module 15 Exercises
1. Build a document ingestion CLI: python ingest.py --input-dir ./docs --chunk-strategy recursive --chunk-size 400 --overlap 50.
   It should scan all .txt and .md files, chunk them, and index them into a named ChromaDB collection.
2. Implement a ChunkQualityScorer that rates chunks on: average sentence length,
   vocabulary richness (unique words / total words), and whether the chunk ends mid-sentence.
   Filter out chunks scoring below a threshold.
3. Compare three chunk sizes (256, 512, 1024 characters) on the same 5-document corpus
   by measuring retrieval Precision@3 against a set of 10 hand-labelled query-answer pairs.
4. Add query expansion to the retrieval pipeline: before embedding the query, use an LLM to generate
   3 semantically different paraphrases of the query, embed all 4 versions, and merge results using reciprocal rank fusion.
"""

if __name__ == "__main__":
    print("Module 15 Exercises ready to implement.")
