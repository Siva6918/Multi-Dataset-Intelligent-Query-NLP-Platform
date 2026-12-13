"""Download 5 public, permissively licensed healthcare datasets into data/raw/."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"

HEADERS = {"User-Agent": "MultiDatasetNLPPlatform/1.0 (+https://github.com/Siva6918/Multi-Dataset-Intelligent-Query-NLP-Platform)"}
TIMEOUT_SEC = 30


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_json(url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    resp = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT_SEC)
    resp.raise_for_status()
    return resp.json()


def download_clinical_trials(out_path: Path) -> dict[str, Any]:
    url = "https://clinicaltrials.gov/api/v2/studies"
    data = _get_json(url, params={"format": "json", "pageSize": 200})
    studies = data.get("studies", [])
    out_path.write_text(json.dumps(studies, indent=2), encoding="utf-8")
    return {
        "name": "ClinicalTrials.gov Studies",
        "file": out_path.name,
        "format": "json",
        "license": "Public Domain (U.S. NLM / NIH)",
        "source_url": f"{url}?format=json&pageSize=200",
        "records": len(studies),
        "bytes": out_path.stat().st_size,
        "sha256": _sha256(out_path),
    }


def download_openfda(out_path: Path) -> dict[str, Any]:
    url = "https://api.fda.gov/drug/label.json"
    all_results: list[dict[str, Any]] = []
    for skip in (0, 100):
        data = _get_json(url, params={"limit": 100, "skip": skip})
        all_results.extend(data.get("results", []))
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    return {
        "name": "openFDA Drug Labeling",
        "file": out_path.name,
        "format": "json",
        "license": "CC0 1.0 / Public Domain (U.S. FDA)",
        "source_url": f"{url}?limit=100",
        "records": len(all_results),
        "bytes": out_path.stat().st_size,
        "sha256": _sha256(out_path),
    }


def _download_hf_rows(dataset: str, config: str, split: str, pages: int) -> list[dict[str, Any]]:
    url = "https://datasets-server.huggingface.co/rows"
    rows: list[dict[str, Any]] = []
    for page in range(pages):
        data = _get_json(
            url,
            params={
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": page * 100,
                "length": 100,
            },
        )
        for item in data.get("rows", []):
            rows.append(item.get("row", {}))
    return rows


def download_medquad(out_path: Path) -> dict[str, Any]:
    rows = _download_hf_rows(
        dataset="keivalya/MedQuad-MedicalQnADataset",
        config="default",
        split="train",
        pages=3,
    )
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return {
        "name": "MedQuAD Medical Q&A",
        "file": out_path.name,
        "format": "json",
        "license": "CC-BY-4.0 (NIH / MedQuAD)",
        "source_url": "https://datasets-server.huggingface.co/rows?dataset=keivalya/MedQuad-MedicalQnADataset&config=default&split=train",
        "records": len(rows),
        "bytes": out_path.stat().st_size,
        "sha256": _sha256(out_path),
    }


def download_pubmedqa(out_path: Path) -> dict[str, Any]:
    rows = _download_hf_rows(
        dataset="qiaojin/PubMedQA",
        config="pqa_labeled",
        split="train",
        pages=2,
    )
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return {
        "name": "PubMedQA Labeled",
        "file": out_path.name,
        "format": "json",
        "license": "MIT License (qiaojin/PubMedQA)",
        "source_url": "https://datasets-server.huggingface.co/rows?dataset=qiaojin/PubMedQA&config=pqa_labeled&split=train",
        "records": len(rows),
        "bytes": out_path.stat().st_size,
        "sha256": _sha256(out_path),
    }


def download_disease_symptoms(out_path: Path) -> dict[str, Any]:
    url = "https://raw.githubusercontent.com/itachi9604/healthcare-chatbot/master/Data/Training.csv"
    resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT_SEC)
    resp.raise_for_status()
    out_path.write_bytes(resp.content)
    line_count = max(0, len(out_path.read_text(encoding="utf-8").splitlines()) - 1)
    return {
        "name": "Disease-Symptom Knowledge Matrix",
        "file": out_path.name,
        "format": "csv",
        "license": "MIT License (itachi9604/healthcare-chatbot)",
        "source_url": url,
        "records": line_count,
        "bytes": out_path.stat().st_size,
        "sha256": _sha256(out_path),
    }


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [
        ("clinical_trials.json", download_clinical_trials),
        ("openfda_drug_labels.json", download_openfda),
        ("medquad_faq.json", download_medquad),
        ("pubmedqa_labeled.json", download_pubmedqa),
        ("disease_symptoms.csv", download_disease_symptoms),
    ]

    manifest_entries: list[dict[str, Any]] = []
    for filename, fn in tasks:
        target = RAW_DIR / filename
        print(f"Downloading {filename}...", flush=True)
        try:
            meta = fn(target)
            manifest_entries.append(meta)
            print(f"  -> OK ({meta['records']} records, {meta['bytes']:,} bytes)")
        except (requests.RequestException, OSError, ValueError) as exc:
            print(f"  -> FAILED: {exc}", file=sys.stderr)
            return 1

    manifest = {
        "downloaded_at": datetime.now(UTC).isoformat(),
        "total_datasets": len(manifest_entries),
        "datasets": manifest_entries,
    }
    (RAW_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"All {len(manifest_entries)} datasets downloaded to {RAW_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
