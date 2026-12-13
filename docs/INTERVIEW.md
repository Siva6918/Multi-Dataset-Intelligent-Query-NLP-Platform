# Design Decisions & Trade-Offs (Interview Guide)

## 1. Why combine MySQL and MongoDB instead of using just one database?
Our 5 datasets have very different shapes:
- **Structured fields** (like a clinical trial's NCT ID, phase, recruitment status, or a drug's generic name and route) are uniform and benefit from **MySQL**'s strict schema and fast indexed lookups.
- **Unstructured text and nested metadata** (like MedQuAD FAQs, PubMedQA context arrays, and symptom lists) vary wildly per dataset and fit naturally in **MongoDB** documents.
- Both share a common `doc_id` key so the search engine can enrich any ranked hit with its structured SQL attributes in one parameterized `WHERE doc_id IN (...)` query.
- For zero-friction local development and CI, we provide transparent SQLite and JSON fallbacks toggled via `.env`.

## 2. Why Hybrid Search (BM25 + Semantic Embeddings) instead of Semantic-only?
- **Dense embeddings (MiniLM)** understand synonyms and intent (e.g., *"heart attack"* matches *"myocardial infarction"*), which pure keyword search misses.
- **BM25** excels at exact medical terms, drug names (e.g., *"ibuprofen"*, *"metformin"*), and trial IDs (e.g., *"NCT0001"*) where dense models can sometimes blur similar-sounding drug names.
- Combining both via `alpha * semantic + (1 - alpha) * bm25` (default `alpha = 0.65`, adjustable in the UI) consistently outperforms either alone on mixed biomedical queries.

## 3. Why ONNX INT8 Quantization?
- Running full PyTorch in production adds ~500 MB+ of RAM and slower cold-start/CPU inference.
- Exporting the fine-tuned MiniLM model to **ONNX** and applying **dynamic INT8 quantization** (`onnxruntime`) cuts model size and speeds up CPU inference for query encoding, keeping p95 latency very low without needing a GPU.

## 4. Why precompute document embeddings offline?
- Document text doesn't change on every user request. Encoding ~937 documents offline (`scripts/build_index.py`) means at query time we only encode **1 short query string** and run a fast NumPy matrix multiplication (`embeddings @ query_vec`), which takes ~1 ms.

## 5. How did we prevent data leakage in fine-tuning & evaluation?
- We constructed query-document pairs across all 5 datasets and performed a **stratified 80/20 split** (`random_state=42`) before any training.
- The held-out 20% test documents/queries are never seen during `MultipleNegativesRankingLoss` fine-tuning, and evaluation retrieves against the **entire corpus** (~937 documents) rather than just a small candidate pool, giving an honest measurement of **Precision@5**, **Recall@5**, and **MRR**.
