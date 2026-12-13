# Software Requirements Specification (SRS)
## Multi-Dataset Intelligent Query & NLP Platform

---

## 1. Introduction

### 1.1 Purpose
This document specifies the functional, non-functional, and architectural requirements for the **Multi-Dataset Intelligent Query & NLP Platform**. The platform enables non-technical users to query five heterogeneous, permissively licensed healthcare datasets in plain English without writing SQL or MongoDB aggregation pipelines.

### 1.2 Scope
The system ingests structured and unstructured healthcare data from five public sources (ClinicalTrials.gov, openFDA Drug Labeling, MedQuAD Medical Q&A, PubMedQA Labeled Abstracts, and Disease-Symptom Knowledge Matrix), normalizes and stores records across a relational database (MySQL / SQLite fallback) and a document store (MongoDB / JSON fallback), builds an offline hybrid search index (BM25 + INT8-quantized ONNX MiniLM embeddings), and exposes a FastAPI REST API consumed by a responsive HTML/CSS/JS web UI.

---

## 2. System Architecture & Data Flow

```mermaid
flowchart LR
    subgraph Sources["5 Public Healthcare Sources"]
        S1["ClinicalTrials.gov (JSON)"]
        S2["openFDA Drug Labels (JSON)"]
        S3["MedQuAD FAQ (Text/JSON)"]
        S4["PubMedQA (Abstracts/JSON)"]
        S5["Disease-Symptom Matrix (CSV)"]
    end

    subgraph Pipeline["Ingestion & Normalization (backend/pipeline/ingest.py)"]
        P1["Clean, Deduplicate & Normalize"]
    end

    subgraph Storage["Dual-Database Storage"]
        DB1[("MySQL / SQLite\nStructured Attributes")]
        DB2[("MongoDB / JSON Store\nFull Text & Metadata")]
    end

    subgraph Offline["Offline Indexing & Fine-Tuning"]
        O1["80/20 Train-Test Fine-Tuning\n(MultipleNegativesRankingLoss)"]
        O2["ONNX Export + INT8 Quantization"]
        O3["Embeddings (.npy) + BM25 Index"]
    end

    subgraph Runtime["Online Query Serving"]
        API["FastAPI Backend (/api/query)"]
        UI["Web UI (HTML/CSS/JS)"]
    end

    Sources --> Pipeline
    Pipeline --> DB1
    Pipeline --> DB2
    DB2 --> O1 --> O2 --> O3
    O3 --> API
    DB1 --> API
    DB2 --> API
    UI <--> API
```

---

## 3. Functional Requirements

| ID | Requirement | Priority |
|---|---|---|
| **FR-1** | **Multi-Source Ingestion:** Download and normalize 5 heterogeneous datasets (JSON APIs, FAQ text, research abstracts, tabular CSV) with content-hash deduplication. | Must Have |
| **FR-2** | **Dual-Engine Persistence:** Store structured attributes (`doc_id`, `entity_name`, `status_or_phase`, `license`) in MySQL (SQLite fallback in local dev) and unstructured text + rich metadata in MongoDB (JSON fallback in local dev). | Must Have |
| **FR-3** | **Plain-English Hybrid Search:** Accept natural-language queries via `POST /api/query` and rank results using configurable `alpha * semantic + (1 - alpha) * bm25`. | Must Have |
| **FR-4** | **Dataset Filtering & Top-K:** Support filtering by `dataset_filter` and configurable `top_k` (1–20). | Must Have |
| **FR-5** | **Explainable Scoring & Provenance:** Return hybrid score, semantic score, BM25 score, confidence percentage, dataset badge, and original source license/URL for every result. | Must Have |
| **FR-6** | **Offline Evaluation & Fine-Tuning:** Provide reproducible 80/20 evaluation (`Precision@5`, `Recall@5`, `MRR`) comparing BM25, pretrained MiniLM, and fine-tuned MiniLM. | Must Have |

---

## 4. Non-Functional Requirements

| ID | Category | Specification |
|---|---|---|
| **NFR-1** | **Latency** | p95 query latency under 100 ms on CPU using INT8-quantized ONNX Runtime (`onnxruntime`). |
| **NFR-2** | **Security** | Parameterized SQLAlchemy queries only (no string interpolation); Pydantic input validation (`min_length=2`, `max_length=500`, bounded `top_k` and `alpha`); HTTPS/TLS termination in production. |
| **NFR-3** | **Reproducibility** | Automated `scripts/download_datasets.py` with SHA-256 manifest; deterministic `random_state=42` splits. |
| **NFR-4** | **Portability** | Containerized via `Dockerfile` and `docker-compose.yml` (MySQL 8, MongoDB 7, FastAPI, Nginx). |

---

## 5. Architectural Trade-Offs

1. **Precomputed NumPy Embeddings vs. Managed Vector DB (Pinecone/Qdrant):** For corpora under ~100k documents, an in-memory float32 NumPy matrix (`~1.4 MB` for ~937 docs at 384-dim) delivers sub-millisecond dot-product search without network hops or extra infrastructure cost. Trade-off: horizontal sharding would be needed above ~1M documents.
2. **ONNX INT8 Quantization vs. PyTorch FP32:** Dynamic INT8 quantization via `onnxruntime` shrinks model footprint and removes PyTorch runtime overhead at query time, trading negligible (<1%) cosine similarity precision for lower memory and faster CPU inference.
3. **Hybrid BM25 + Dense Retrieval vs. Pure Dense:** Clinical queries frequently contain exact drug names, NCT IDs, or rare symptom terms where BM25 excels, while paraphrased patient questions benefit from dense BERT embeddings. Alpha fusion captures both.
4. **Dual Storage (MySQL + MongoDB) vs. Single Store:** MySQL enforces relational schema and fast indexed lookups for structured trial/drug fields, while MongoDB natively accommodates variable-schema metadata across 5 disparate sources.
