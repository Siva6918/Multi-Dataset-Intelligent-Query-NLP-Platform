"""Integration tests for FastAPI endpoints and input validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from rank_bm25 import BM25Okapi

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.search import tokenize


def _create_test_client(tmp_path: Path) -> TestClient:
    cfg = Settings(
        use_sqlite_fallback=True,
        sqlite_path=str(tmp_path / "structured.db"),
        use_mongo_fallback=True,
        mongo_fallback_path=str(tmp_path / "mongo.json"),
        index_dir=str(tmp_path / "index"),
        use_onnx=False,
    )
    app = create_app(cfg)

    with TestClient(app) as client:
        sdb = app.state.structured_db
        ddb = app.state.doc_store
        engine = app.state.search_engine

        docs = [
            {
                "doc_id": "mq_1",
                "source_dataset": "medquad",
                "record_type": "medical_faq",
                "title": "What is asthma?",
                "content": "Asthma is a chronic lung condition causing airway inflammation.",
                "license": "CC-BY-4.0",
                "source_url": "https://example.org/asthma",
                "metadata": {"qtype": "information"},
            }
        ]
        struct = [
            {
                "doc_id": "mq_1",
                "source_dataset": "medquad",
                "record_type": "medical_faq",
                "title": "What is asthma?",
                "entity_name": "information",
                "status_or_phase": "FAQ",
                "license": "CC-BY-4.0",
            }
        ]
        sdb.replace_all(struct)
        ddb.replace_all(docs)

        engine.embeddings = np.array([[1.0, 0.0]], dtype=np.float32)
        engine.doc_ids = ["mq_1"]
        engine.doc_datasets = ["medquad"]
        engine.bm25 = BM25Okapi([tokenize(docs[0]["content"])])
        engine.encode_query = lambda q: np.array([1.0, 0.0], dtype=np.float32)
        engine.encoder_backend = "mock_unit"
        engine.is_loaded = True

        yield client


def test_api_health_datasets_query_and_record(tmp_path: Path) -> None:
    for client in _create_test_client(tmp_path):
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["index_loaded"] is True

        ds = client.get("/api/datasets")
        assert ds.status_code == 200
        assert ds.json()["total_documents"] == 1

        q = client.post("/api/query", json={"query": "what is asthma", "top_k": 5})
        assert q.status_code == 200
        body = q.json()
        assert len(body["results"]) == 1
        assert body["results"][0]["doc_id"] == "mq_1"

        rec = client.get("/api/record/mq_1")
        assert rec.status_code == 200
        assert rec.json()["structured"]["entity_name"] == "information"

        missing = client.get("/api/record/nonexistent_id")
        assert missing.status_code == 404

        bad_q = client.post("/api/query", json={"query": " ", "top_k": 5})
        assert bad_q.status_code == 422
