# Data Sources & Licensing

All five datasets belong to the **Healthcare & Biomedical Knowledge** domain and are publicly available under permissive licenses. None of the raw datasets exceed 50 MB, and all are downloaded dynamically via `scripts/download_datasets.py` into `data/raw/` (gitignored).

| # | Dataset Name | Source URL | Format | License | Records (Target) | Role in Platform |
|---|---|---|---|---|---|---|
| 1 | **ClinicalTrials.gov Studies (API v2)** | `https://clinicaltrials.gov/api/v2/studies?format=json&pageSize=200` | JSON | Public Domain (U.S. NLM / NIH) | 200 studies | Structured trial metadata (NCT ID, phase, status, condition, enrollment) in MySQL + trial summaries in MongoDB |
| 2 | **openFDA Drug Labeling** | `https://api.fda.gov/drug/label.json?limit=100` | JSON | CC0 1.0 / Public Domain (U.S. FDA) | 200 drug labels | Structured drug registry (brand, generic, route, manufacturer) in MySQL + indications/warnings/dosage in MongoDB |
| 3 | **MedQuAD Medical Q&A** | `https://datasets-server.huggingface.co/rows?dataset=keivalya/MedQuad-MedicalQnADataset&config=default&split=train` | JSON (FAQ Text) | CC-BY-4.0 (NIH / MedQuAD) | 300 Q&A pairs | Unstructured patient FAQ questions and answers in MongoDB + topic index in MySQL |
| 4 | **PubMedQA Labeled** | `https://datasets-server.huggingface.co/rows?dataset=qiaojin/PubMedQA&config=pqa_labeled&split=train` | JSON (Research Abstracts) | MIT License (`qiaojin/PubMedQA`) | 200 QA abstracts | Biomedical research questions, context abstracts, and long answers in MongoDB + PubMed IDs/decisions in MySQL |
| 5 | **Disease-Symptom Knowledge Matrix** | `https://raw.githubusercontent.com/itachi9604/healthcare-chatbot/master/Data/Training.csv` | CSV (Tabular) | MIT License (`itachi9604/healthcare-chatbot`) | 4,920 rows (41 diseases) | Aggregated into structured disease-symptom counts in MySQL + natural-language symptom profiles in MongoDB |

## Reproducibility

Run the download script from the repository root:

```bash
python scripts/download_datasets.py
```

This fetches all five datasets into `data/raw/` and writes `data/raw/manifest.json` with exact byte sizes, SHA-256 checksums, and record counts.
