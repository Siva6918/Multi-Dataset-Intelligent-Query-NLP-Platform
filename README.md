# Multi-Dataset Intelligent Query & NLP Platform

An end-to-end plain-English search and question-answering platform over **5 heterogeneous, permissively licensed healthcare & biomedical datasets** stored across **MySQL** (structured attributes) and **MongoDB** (unstructured text & metadata), powered by **BM25 + INT8-quantized ONNX MiniLM** hybrid retrieval.

---

## Problem Statement

Healthcare and biomedical knowledge is scattered across incompatible formats—clinical trial JSON APIs, FDA drug labels, patient FAQ pages, PubMed research abstracts, and tabular symptom-disease matrices. Non-technical users cannot write SQL or MongoDB queries to cross-reference them. This platform normalizes all five sources into a unified dual-database architecture and lets users ask questions in plain English.

---

## Architecture

```mermaid
flowchart LR
    A["5 Public Datasets\n(JSON, FAQ, Abstracts, CSV)"] --> B["Ingestion & Normalization\n(backend/pipeline/ingest.py)"]
    B --> C[("MySQL / SQLite\nStructured Records")]
    B --> D[("MongoDB / JSON Store\nFull Text & Metadata")]
    D --> E["80/20 Fine-Tuning\n(MiniLM + MNRL)"]
    E --> F["ONNX INT8 Quantization\n(23.49 MB)"]
    F --> G["Offline Index\n(Embeddings + BM25)"]
    G --> H["FastAPI Backend\n(/api/query, /api/datasets)"]
    C --> H
    D --> H
    H --> I["Web UI\n(HTML / CSS / JS)"]
```

---

## 5 Public Datasets & Licenses

All datasets are downloaded reproducibly via `scripts/download_datasets.py` (see [`DATA_SOURCES.md`](DATA_SOURCES.md) for full details):

| # | Dataset | Format | License | Raw Records |
|---|---|---|---|---|
| 1 | **ClinicalTrials.gov Studies (API v2)** | JSON | Public Domain (U.S. NLM / NIH) | 200 studies |
| 2 | **openFDA Drug Labeling** | JSON | CC0 1.0 / Public Domain (U.S. FDA) | 200 labels |
| 3 | **MedQuAD Medical Q&A** | JSON (FAQ Text) | CC-BY-4.0 (NIH / MedQuAD) | 300 Q&A pairs |
| 4 | **PubMedQA Labeled** | JSON (Abstracts) | MIT License (`qiaojin/PubMedQA`) | 200 abstracts |
| 5 | **Disease-Symptom Knowledge Matrix** | CSV (Tabular) | MIT License (`itachi9604/healthcare-chatbot`) | 4,920 rows (41 diseases) |

After cleaning and content-hash deduplication, **937 unified documents** and **937 structured records** are indexed.

---

## Evaluation Results (Held-Out 20% Test Split)

Evaluated via `python -m scripts.train_and_eval` on **162 held-out test queries** (80/20 stratified split from 807 query-document pairs, zero leakage) retrieving over the full **937-document corpus**:

| Retriever | Precision@5 | Recall@5 (Hit@5) | MRR |
|---|---:|---:|---:|
| **BM25 (`rank_bm25`)** | **0.1988** | **0.9938** | 0.9379 |
| **Pretrained (`all-MiniLM-L6-v2`)** | 0.1901 | 0.9506 | 0.9027 |
| **Fine-Tuned (`all-MiniLM-L6-v2`, 2 epochs MNRL)** | 0.1975 | 0.9877 | **0.9673** |

*Note: With 1 relevant document per query, the theoretical maximum Precision@5 is `1/5 = 0.2000`. Fine-tuning improved dense MRR by **+0.0646** (`0.9027 → 0.9673`), outperforming BM25 on MRR while BM25 slightly led on Precision@5—motivating hybrid alpha fusion.*

---

## ONNX INT8 Quantization & p95 Query Latency

Measured via `python -m scripts.build_index` over **50 end-to-end hybrid queries** on CPU (`onnx_quantized`, `model_quantized.onnx` = **23.49 MB**, 937 documents, 384-dim):

| Metric | Latency (ms) |
|---|---:|
| **Mean** | 26.94 ms |
| **p50** | 26.71 ms |
| **p95** | **30.19 ms** |
| **p99** | 32.61 ms |

---

## Quickstart (Local)

```bash
cp .env.example .env
uv venv .venv --python 3.12
.venv\Scripts\Activate.ps1   # or: source .venv/bin/activate
uv pip install -r requirements.txt

python scripts/download_datasets.py
python -m backend.pipeline.ingest
python -m scripts.train_and_eval
python -m scripts.build_index

uvicorn backend.app.main:app --reload
```

Open `http://127.0.0.1:8000` for the web UI, or `http://127.0.0.1:8000/docs` for Swagger/OpenAPI.

## Testing & Linting

```bash
ruff check backend scripts tests
pytest -v
```

## Documentation & Deployment

- [`DATA_SOURCES.md`](DATA_SOURCES.md) — Dataset URLs, formats, and licenses
- [`docs/SRS.md`](docs/SRS.md) — IEEE-style Software Requirements Specification & Mermaid diagrams
- [`docs/INTERVIEW.md`](docs/INTERVIEW.md) — Design decisions & trade-offs
- [`MANUAL_STEPS.md`](MANUAL_STEPS.md) — Docker Compose, Railway + MySQL, MongoDB Atlas, and Vercel deployment

## Limitations

- **Corpus Scale:** In-memory NumPy cosine similarity (`embeddings.npy`) is ultra-fast up to ~100k documents; larger corpora would require an ANN index (FAISS/HNSW) or managed vector database.
- **No Medical Advice:** All retrieved results are for informational/research purposes only and do not constitute clinical diagnosis.
- **Static Snapshot:** Datasets are ingested via batch pipeline (`ingest.py`); real-time streaming updates would require incremental indexing.
