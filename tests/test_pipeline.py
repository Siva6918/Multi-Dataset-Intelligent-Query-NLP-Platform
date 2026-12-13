"""Unit tests for dataset parsing, cleaning, deduplication, and ingestion."""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.config import Settings
from backend.app.db import DocumentStore, StructuredDB
from backend.pipeline.ingest import (
    clean_text,
    deduplicate,
    parse_clinical_trials,
    parse_disease_symptoms,
    parse_medquad,
    parse_openfda,
    parse_pubmedqa,
    run_ingestion,
)


def _create_sample_raw_dir(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "clinical_trials.json").write_text(
        json.dumps(
            [
                {
                    "protocolSection": {
                        "identificationModule": {"nctId": "NCT0001", "briefTitle": "Diabetes Study"},
                        "statusModule": {"overallStatus": "RECRUITING"},
                        "conditionsModule": {"conditions": ["Type 2 Diabetes"]},
                        "designModule": {"phases": ["PHASE3"]},
                        "descriptionModule": {"briefSummary": "Testing metformin efficacy."},
                        "armsInterventionsModule": {"interventions": [{"name": "Metformin"}]},
                    }
                }
            ]
        ),
        encoding="utf-8",
    )
    (raw_dir / "openfda_drug_labels.json").write_text(
        json.dumps(
            [
                {
                    "id": "label-1",
                    "openfda": {
                        "brand_name": ["Advil"],
                        "generic_name": ["IBUPROFEN"],
                        "route": ["ORAL"],
                        "manufacturer_name": ["Pfizer"],
                    },
                    "indications_and_usage": ["Temporary relief of minor aches and pains."],
                    "warnings": ["Stomach bleeding warning."],
                    "dosage_and_administration": ["Take 1 tablet every 4 to 6 hours."],
                }
            ]
        ),
        encoding="utf-8",
    )
    (raw_dir / "medquad_faq.json").write_text(
        json.dumps(
            [
                {
                    "qtype": "symptoms",
                    "Question": "What are the symptoms of asthma?",
                    "Answer": "Wheezing, shortness of breath, and coughing.",
                }
            ]
        ),
        encoding="utf-8",
    )
    (raw_dir / "pubmedqa_labeled.json").write_text(
        json.dumps(
            [
                {
                    "pubid": 123456,
                    "question": "Does exercise reduce blood pressure?",
                    "context": {"contexts": ["Regular aerobic exercise lowers systolic BP."]},
                    "long_answer": "Yes, aerobic training significantly lowers blood pressure.",
                    "final_decision": "yes",
                }
            ]
        ),
        encoding="utf-8",
    )
    (raw_dir / "disease_symptoms.csv").write_text(
        "fever,cough,headache,prognosis\n1,1,0,Flu\n1,1,0,Flu\n0,0,1,Migraine\n",
        encoding="utf-8",
    )


def test_clean_text_normalizes_whitespace() -> None:
    assert clean_text("  hello   world \n\t test ") == "hello world test"
    assert clean_text(None) == ""


def test_deduplicate_removes_duplicate_ids_and_content() -> None:
    s = [
        {"doc_id": "d1", "source_dataset": "medquad", "record_type": "faq", "title": "A", "entity_name": "x", "license": "MIT"},
        {"doc_id": "d1", "source_dataset": "medquad", "record_type": "faq", "title": "A", "entity_name": "x", "license": "MIT"},
        {"doc_id": "d2", "source_dataset": "medquad", "record_type": "faq", "title": "A", "entity_name": "x", "license": "MIT"},
    ]
    d = [
        {"doc_id": "d1", "source_dataset": "medquad", "content": "Same content"},
        {"doc_id": "d1", "source_dataset": "medquad", "content": "Same content"},
        {"doc_id": "d2", "source_dataset": "medquad", "content": "Same content"},
    ]
    cs, cd = deduplicate(s, d)
    assert len(cs) == 1
    assert len(cd) == 1


def test_individual_parsers_and_full_ingestion(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    _create_sample_raw_dir(raw_dir)

    assert len(parse_clinical_trials(raw_dir / "clinical_trials.json")[1]) == 1
    assert len(parse_openfda(raw_dir / "openfda_drug_labels.json")[1]) == 1
    assert len(parse_medquad(raw_dir / "medquad_faq.json")[1]) == 1
    assert len(parse_pubmedqa(raw_dir / "pubmedqa_labeled.json")[1]) == 1
    assert len(parse_disease_symptoms(raw_dir / "disease_symptoms.csv")[1]) == 2

    cfg = Settings(
        use_sqlite_fallback=True,
        sqlite_path=str(tmp_path / "structured.db"),
        use_mongo_fallback=True,
        mongo_fallback_path=str(tmp_path / "mongo.json"),
    )
    summary = run_ingestion(raw_dir=raw_dir, settings=cfg)
    assert summary["deduplicated_documents"] == 6
    assert summary["structured_records"] == 6

    sdb = StructuredDB(cfg)
    ddb = DocumentStore(cfg)
    assert sdb.total_count() == 6
    assert ddb.total_count() == 6
