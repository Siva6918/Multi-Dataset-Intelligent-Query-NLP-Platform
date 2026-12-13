"""Ingestion, cleaning, deduplication, and normalization pipeline for all 5 datasets."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from backend.app.config import ROOT_DIR, Settings, get_settings
from backend.app.db import DocumentStore, StructuredDB

RAW_DIR = ROOT_DIR / "data" / "raw"

_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    return _WHITESPACE_RE.sub(" ", str(text)).strip()


def _content_hash(source_dataset: str, text: str) -> str:
    return hashlib.sha256(f"{source_dataset}:{text.lower()}".encode()).hexdigest()[:16]


def _first_str(val: Any, default: str = "Unknown") -> str:
    if isinstance(val, list) and val:
        return clean_text(val[0]) or default
    if isinstance(val, str):
        return clean_text(val) or default
    return default


def parse_clinical_trials(raw_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    studies = json.loads(raw_path.read_text(encoding="utf-8"))
    structured, docs = [], []
    license_str = "Public Domain (U.S. NLM / NIH)"

    for item in studies:
        proto = item.get("protocolSection", {})
        ident = proto.get("identificationModule", {})
        status_mod = proto.get("statusModule", {})
        cond_mod = proto.get("conditionsModule", {})
        design_mod = proto.get("designModule", {})
        desc_mod = proto.get("descriptionModule", {})
        arms_mod = proto.get("armsInterventionsModule", {})

        nct_id = clean_text(ident.get("nctId"))
        title = clean_text(ident.get("briefTitle"))
        summary = clean_text(desc_mod.get("briefSummary"))
        if not nct_id or not title:
            continue

        conditions = [clean_text(c) for c in cond_mod.get("conditions", []) if clean_text(c)]
        interventions = [
            clean_text(i.get("name"))
            for i in arms_mod.get("interventions", [])
            if clean_text(i.get("name"))
        ]
        phases = [clean_text(p) for p in design_mod.get("phases", []) if clean_text(p)]
        status = clean_text(status_mod.get("overallStatus")) or "UNKNOWN"
        phase_str = ", ".join(phases) if phases else "N/A"
        cond_str = ", ".join(conditions[:4]) if conditions else "General"

        content = clean_text(
            f"Clinical Trial {nct_id}: {title}. "
            f"Conditions: {cond_str}. "
            f"Interventions: {', '.join(interventions[:5]) or 'None listed'}. "
            f"Status: {status}. Phase: {phase_str}. "
            f"Summary: {summary}"
        )
        doc_id = f"ct_{nct_id}"
        structured.append(
            {
                "doc_id": doc_id,
                "source_dataset": "clinical_trials",
                "record_type": "clinical_trial",
                "title": title,
                "entity_name": cond_str,
                "status_or_phase": f"{status} | {phase_str}",
                "license": license_str,
            }
        )
        docs.append(
            {
                "doc_id": doc_id,
                "source_dataset": "clinical_trials",
                "record_type": "clinical_trial",
                "title": title,
                "content": content,
                "license": license_str,
                "source_url": f"https://clinicaltrials.gov/study/{nct_id}",
                "metadata": {
                    "nct_id": nct_id,
                    "conditions": conditions,
                    "interventions": interventions[:6],
                    "status": status,
                    "phases": phases,
                },
            }
        )
    return structured, docs


def parse_openfda(raw_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    labels = json.loads(raw_path.read_text(encoding="utf-8"))
    structured, docs = [], []
    license_str = "CC0 1.0 / Public Domain (U.S. FDA)"

    for idx, item in enumerate(labels):
        openfda = item.get("openfda", {})
        brand = _first_str(openfda.get("brand_name"), "")
        generic = _first_str(openfda.get("generic_name"), "")
        route = _first_str(openfda.get("route"), "N/A")
        manufacturer = _first_str(openfda.get("manufacturer_name"), "Unknown")

        indications = _first_str(item.get("indications_and_usage"), "")
        warnings = _first_str(item.get("warnings") or item.get("warnings_and_cautions"), "")
        dosage = _first_str(item.get("dosage_and_administration"), "")

        display_name = brand or generic or f"FDA Drug Label #{idx + 1}"
        if not (indications or warnings or dosage):
            continue

        label_id = clean_text(item.get("id")) or _content_hash("openfda", f"{display_name}_{idx}")
        doc_id = f"fda_{label_id[:24]}"

        content = clean_text(
            f"Drug Label: {display_name} (Generic: {generic or 'N/A'}, Route: {route}). "
            f"Indications and Usage: {indications[:700]} "
            f"Dosage: {dosage[:400]} "
            f"Warnings: {warnings[:500]}"
        )
        structured.append(
            {
                "doc_id": doc_id,
                "source_dataset": "openfda",
                "record_type": "drug_label",
                "title": f"{display_name} ({generic})" if generic and generic != display_name else display_name,
                "entity_name": generic or display_name,
                "status_or_phase": route,
                "license": license_str,
            }
        )
        docs.append(
            {
                "doc_id": doc_id,
                "source_dataset": "openfda",
                "record_type": "drug_label",
                "title": display_name,
                "content": content,
                "license": license_str,
                "source_url": "https://api.fda.gov/drug/label.json",
                "metadata": {
                    "brand_name": brand,
                    "generic_name": generic,
                    "manufacturer": manufacturer,
                    "route": route,
                },
            }
        )
    return structured, docs


def parse_medquad(raw_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = json.loads(raw_path.read_text(encoding="utf-8"))
    structured, docs = [], []
    license_str = "CC-BY-4.0 (NIH / MedQuAD)"

    for idx, row in enumerate(rows):
        qtype = clean_text(row.get("qtype")) or "general"
        question = clean_text(row.get("Question"))
        answer = clean_text(row.get("Answer"))
        if not question or not answer:
            continue

        doc_id = f"mq_{idx:04d}_{_content_hash('medquad', question)[:8]}"
        content = clean_text(f"Medical FAQ ({qtype}): Question: {question} Answer: {answer}")

        structured.append(
            {
                "doc_id": doc_id,
                "source_dataset": "medquad",
                "record_type": "medical_faq",
                "title": question[:512],
                "entity_name": qtype,
                "status_or_phase": "FAQ",
                "license": license_str,
            }
        )
        docs.append(
            {
                "doc_id": doc_id,
                "source_dataset": "medquad",
                "record_type": "medical_faq",
                "title": question,
                "content": content,
                "license": license_str,
                "source_url": "https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset",
                "metadata": {"qtype": qtype, "question": question},
            }
        )
    return structured, docs


def parse_pubmedqa(raw_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = json.loads(raw_path.read_text(encoding="utf-8"))
    structured, docs = [], []
    license_str = "MIT License (qiaojin/PubMedQA)"

    for row in rows:
        pubid = clean_text(str(row.get("pubid", "")))
        question = clean_text(row.get("question"))
        long_answer = clean_text(row.get("long_answer"))
        decision = clean_text(row.get("final_decision")) or "unknown"
        ctx_obj = row.get("context", {})
        contexts = ctx_obj.get("contexts", []) if isinstance(ctx_obj, dict) else []
        context_text = clean_text(" ".join(str(c) for c in contexts[:3]))

        if not pubid or not question:
            continue

        doc_id = f"pm_{pubid}"
        content = clean_text(
            f"PubMed Research Question (PMID {pubid}): {question} "
            f"Decision: {decision}. "
            f"Conclusion: {long_answer} "
            f"Abstract Context: {context_text[:900]}"
        )
        structured.append(
            {
                "doc_id": doc_id,
                "source_dataset": "pubmedqa",
                "record_type": "research_abstract",
                "title": question[:512],
                "entity_name": f"PMID:{pubid}",
                "status_or_phase": f"decision:{decision}",
                "license": license_str,
            }
        )
        docs.append(
            {
                "doc_id": doc_id,
                "source_dataset": "pubmedqa",
                "record_type": "research_abstract",
                "title": question,
                "content": content,
                "license": license_str,
                "source_url": f"https://pubmed.ncbi.nlm.nih.gov/{pubid}/",
                "metadata": {"pubid": pubid, "final_decision": decision},
            }
        )
    return structured, docs


def parse_disease_symptoms(raw_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    df = pd.read_csv(raw_path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    if "prognosis" not in df.columns:
        return [], []

    symptom_cols = [c for c in df.columns if c != "prognosis"]
    structured, docs = [], []
    license_str = "MIT License (itachi9604/healthcare-chatbot)"

    for disease, group in df.groupby("prognosis"):
        disease_name = clean_text(str(disease))
        if not disease_name:
            continue
        # Active symptoms present in >50% of records for this disease
        freq = group[symptom_cols].mean()
        active_symptoms = [
            col.replace("_", " ").strip()
            for col, val in freq.items()
            if float(val) >= 0.5
        ]
        doc_id = f"ds_{_content_hash('disease_symptoms', disease_name)[:12]}"
        symptom_list = ", ".join(active_symptoms) if active_symptoms else "general clinical presentation"
        content = clean_text(
            f"Disease Symptom Profile: {disease_name}. "
            f"Associated symptoms ({len(active_symptoms)}): {symptom_list}. "
            f"Observed across {len(group)} clinical training cases."
        )
        structured.append(
            {
                "doc_id": doc_id,
                "source_dataset": "disease_symptoms",
                "record_type": "disease_profile",
                "title": f"{disease_name} — Symptom Profile",
                "entity_name": disease_name,
                "status_or_phase": f"{len(active_symptoms)} symptoms",
                "license": license_str,
            }
        )
        docs.append(
            {
                "doc_id": doc_id,
                "source_dataset": "disease_symptoms",
                "record_type": "disease_profile",
                "title": f"{disease_name} Symptom Profile",
                "content": content,
                "license": license_str,
                "source_url": "https://github.com/itachi9604/healthcare-chatbot",
                "metadata": {
                    "disease": disease_name,
                    "symptom_count": len(active_symptoms),
                    "symptoms": active_symptoms,
                    "case_count": len(group),
                },
            }
        )
    return structured, docs


def deduplicate(
    structured: list[dict[str, Any]], docs: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    clean_docs: list[dict[str, Any]] = []
    valid_ids: set[str] = set()

    for doc in docs:
        doc_id = doc["doc_id"]
        chash = _content_hash(doc["source_dataset"], doc["content"])
        if doc_id in seen_ids or chash in seen_hashes:
            continue
        seen_ids.add(doc_id)
        seen_hashes.add(chash)
        valid_ids.add(doc_id)
        clean_docs.append(doc)

    clean_structured = [r for r in structured if r["doc_id"] in valid_ids]
    # Deduplicate structured by doc_id as well
    dedup_struct: list[dict[str, Any]] = []
    seen_s: set[str] = set()
    for r in clean_structured:
        if r["doc_id"] not in seen_s:
            seen_s.add(r["doc_id"])
            dedup_struct.append(r)

    return dedup_struct, clean_docs


def run_ingestion(raw_dir: Path = RAW_DIR, settings: Settings | None = None) -> dict[str, int]:
    settings = settings or get_settings()
    all_structured: list[dict[str, Any]] = []
    all_docs: list[dict[str, Any]] = []

    parsers = [
        ("clinical_trials.json", parse_clinical_trials),
        ("openfda_drug_labels.json", parse_openfda),
        ("medquad_faq.json", parse_medquad),
        ("pubmedqa_labeled.json", parse_pubmedqa),
        ("disease_symptoms.csv", parse_disease_symptoms),
    ]

    for filename, parser in parsers:
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing raw dataset: {path}. Run scripts/download_datasets.py first.")
        s_rows, d_rows = parser(path)
        all_structured.extend(s_rows)
        all_docs.extend(d_rows)

    clean_structured, clean_docs = deduplicate(all_structured, all_docs)

    sdb = StructuredDB(settings)
    ddb = DocumentStore(settings)
    s_count = sdb.replace_all(clean_structured)
    d_count = ddb.replace_all(clean_docs)

    return {
        "raw_documents": len(all_docs),
        "deduplicated_documents": d_count,
        "structured_records": s_count,
    }


def main() -> int:
    summary = run_ingestion()
    print(f"Ingestion complete: {json.dumps(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
