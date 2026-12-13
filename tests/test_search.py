"""Unit tests for HybridSearchEngine (BM25 + semantic fusion + filtering)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backend.app.config import Settings
from backend.app.db import DocumentStore, StructuredDB
from backend.app.search import HybridSearchEngine, tokenize


def _setup_synthetic_index(tmp_path: Path) -> tuple[Settings, StructuredDB, DocumentStore]:
    cfg = Settings(
        use_sqlite_fallback=True,
        sqlite_path=str(tmp_path / "structured.db"),
        use_mongo_fallback=True,
        mongo_fallback_path=str(tmp_path / "mongo.json"),
        index_dir=str(tmp_path / "index"),
        use_onnx=False,
    )
    sdb = StructuredDB(cfg)
    ddb = DocumentStore(cfg)

    docs = [
        {
            "doc_id": "ct_1",
            "source_dataset": "clinical_trials",
            "record_type": "clinical_trial",
            "title": "Breast Cancer Immunotherapy Trial",
            "content": "Phase 3 clinical trial evaluating pembrolizumab in breast cancer patients.",
            "license": "Public Domain",
            "source_url": "https://clinicaltrials.gov/study/NCT1",
            "metadata": {"status": "RECRUITING"},
        },
        {
            "doc_id": "fda_1",
            "source_dataset": "openfda",
            "record_type": "drug_label",
            "title": "Ibuprofen Oral Tablet",
            "content": "Ibuprofen is a nonsteroidal anti-inflammatory drug for pain and fever.",
            "license": "CC0 1.0",
            "source_url": "https://api.fda.gov/drug/label.json",
            "metadata": {"route": "ORAL"},
        },
    ]
    struct = [
        {
            "doc_id": "ct_1",
            "source_dataset": "clinical_trials",
            "record_type": "clinical_trial",
            "title": "Breast Cancer Immunotherapy Trial",
            "entity_name": "Breast Cancer",
            "status_or_phase": "RECRUITING | PHASE3",
            "license": "Public Domain",
        },
        {
            "doc_id": "fda_1",
            "source_dataset": "openfda",
            "record_type": "drug_label",
            "title": "Ibuprofen Oral Tablet",
            "entity_name": "IBUPROFEN",
            "status_or_phase": "ORAL",
            "license": "CC0 1.0",
        },
    ]
    sdb.replace_all(struct)
    ddb.replace_all(docs)

    idx_dir = Path(cfg.index_dir)
    idx_dir.mkdir(parents=True, exist_ok=True)
    # Orthogonal unit vectors for deterministic semantic scores
    embs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    np.save(idx_dir / "embeddings.npy", embs)
    (idx_dir / "doc_ids.json").write_text(json.dumps(["ct_1", "fda_1"]), encoding="utf-8")
    (idx_dir / "doc_datasets.json").write_text(json.dumps(["clinical_trials", "openfda"]), encoding="utf-8")
    corpus = [tokenize(f"{d['title']} {d['content']}") for d in docs]
    (idx_dir / "bm25_corpus.json").write_text(json.dumps(corpus), encoding="utf-8")

    return cfg, sdb, ddb


def test_hybrid_search_ranking_and_filtering(tmp_path: Path) -> None:
    cfg, sdb, ddb = _setup_synthetic_index(tmp_path)
    engine = HybridSearchEngine(cfg, sdb, ddb)
    # Load index data manually without downloading HF model
    engine.embeddings = np.load(Path(cfg.index_dir) / "embeddings.npy")
    engine.doc_ids = ["ct_1", "fda_1"]
    engine.doc_datasets = ["clinical_trials", "openfda"]
    from rank_bm25 import BM25Okapi

    engine.bm25 = BM25Okapi(json.loads((Path(cfg.index_dir) / "bm25_corpus.json").read_text()))
    engine.encode_query = lambda q: np.array([1.0, 0.0, 0.0], dtype=np.float32)  # matches ct_1
    engine.encoder_backend = "mock_unit"
    engine.is_loaded = True

    res = engine.search("breast cancer immunotherapy", top_k=2, alpha=0.5)
    assert res["total_candidates"] == 2
    assert res["results"][0]["doc_id"] == "ct_1"
    assert res["results"][0]["structured"]["entity_name"] == "Breast Cancer"

    filtered = engine.search("pain fever", top_k=2, dataset_filter="openfda", alpha=0.0)
    assert filtered["total_candidates"] == 1
    assert filtered["results"][0]["doc_id"] == "fda_1"
