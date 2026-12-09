# Panduan Singkat Retrieval-Augmented Generation (RAG)

## Apa itu RAG?
Retrieval-Augmented Generation (RAG) adalah arsitektur AI yang menggabungkan kemampuan pencarian informasi (retrieval) dari basis pengetahuan eksternal dengan kemampuan generasi teks dari Large Language Model (LLM). Teknik ini mengurangi risiko halusinasi dan memungkinkan LLM menjawab pertanyaan berdasarkan dokumen terbaru atau data privat perusahaan tanpa perlu melatih ulang (fine-tuning) model.

## Komponen Utama Pipeline RAG
1. **Document Ingestion & Chunking**: Dokumen panjang (PDF, Markdown, TXT) dipecah menjadi potongan-potongan kecil (chunks) agar sesuai dengan batas konteks dan menjaga akurasi pencarian semantik. Ukuran chunk yang umum dipakai berkisar antara 300 hingga 800 karakter dengan overlap sekitar 50 hingga 100 karakter.
2. **Embedding**: Setiap chunk teks diubah menjadi vektor numerik berdimensi tinggi menggunakan model embedding seperti `text-embedding-3-large` atau `text-embedding-3-small`.
3. **Vector Database**: Vektor disimpan di database khusus seperti ChromaDB, Pinecone, Qdrant, atau Weaviate untuk mendukung pencarian kemiripan kosinus (cosine similarity) secara cepat.
4. **Retrieval & Reranking**: Saat pengguna mengajukan pertanyaan, pertanyaan di-embed lalu dicocokkan dengan top-k chunk paling relevan. Opsional, tahap reranking menggunakan LLM atau cross-encoder dapat menyaring hasil agar lebih presisi.
5. **Generation**: Chunk yang terpilih disuntikkan ke dalam system prompt sebagai konteks, lalu LLM menghasilkan jawaban yang berdasar (grounded) pada konteks tersebut.

## Tips Evaluasi Sistem RAG
- **Faithfulness**: Memastikan setiap klaim dalam jawaban benar-benar didukung oleh konteks yang diambil.
- **Answer Relevance**: Mengukur seberapa tepat jawaban menjawab pertanyaan pengguna.
- **Context Recall**: Mengukur apakah informasi kunci (ground truth) berhasil ditemukan oleh retriever.
