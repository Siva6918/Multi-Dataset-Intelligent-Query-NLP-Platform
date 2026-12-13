"""Create 80/20 query-document benchmark, fine-tune MiniLM, and evaluate BM25 vs Pretrained vs Fine-tuned."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.model_selection import train_test_split

from backend.app.config import Settings, get_settings
from backend.app.db import DocumentStore
from backend.app.search import tokenize


def build_query_doc_pairs(docs: list[dict[str, Any]], seed: int = 42) -> list[dict[str, str]]:
    """Generate realistic plain-English query -> doc_id pairs across all 5 datasets."""
    rng = random.Random(seed)
    pairs: list[dict[str, str]] = []

    for doc in docs:
        ds = doc["source_dataset"]
        doc_id = doc["doc_id"]
        meta = doc.get("metadata", {})
        query = ""

        if ds == "clinical_trials":
            conds = meta.get("conditions") or []
            intervs = meta.get("interventions") or []
            if conds and intervs:
                query = f"clinical study for {conds[0]} with {intervs[0]}"
            elif conds:
                query = f"ongoing clinical trial investigating {conds[0]}"
        elif ds == "openfda":
            generic = meta.get("generic_name") or meta.get("brand_name") or ""
            route = meta.get("route") or ""
            if generic:
                query = f"drug label indications warnings for {generic} {route}".strip()
        elif ds == "medquad":
            q = meta.get("question") or ""
            if q:
                query = q
        elif ds == "pubmedqa":
            q = doc.get("title") or ""
            if q:
                query = q
        elif ds == "disease_symptoms":
            symptoms = meta.get("symptoms") or []
            if len(symptoms) >= 3:
                chosen = rng.sample(symptoms, k=min(4, len(symptoms)))
                query = f"what condition causes {', '.join(chosen)}"

        if query and len(query) >= 10:
            pairs.append(
                {
                    "query": query,
                    "doc_id": doc_id,
                    "source_dataset": ds,
                    "doc_text": f"{doc.get('title', '')}. {doc.get('content', '')}",
                }
            )
    return pairs


def evaluate_rankings(
    ranked_indices_per_query: list[list[int]],
    gold_indices: list[int],
    k: int = 5,
) -> dict[str, float]:
    """Compute Precision@5, Recall@5 (Hit@5), and MRR on a held-out test set."""
    precisions: list[float] = []
    recalls: list[float] = []
    mrrs: list[float] = []

    for ranked, gold in zip(ranked_indices_per_query, gold_indices):
        top_k = ranked[:k]
        hit = 1.0 if gold in top_k else 0.0
        precisions.append(hit / k)
        recalls.append(hit)
        if gold in ranked:
            rank_pos = ranked.index(gold) + 1
            mrrs.append(1.0 / rank_pos)
        else:
            mrrs.append(0.0)

    n = max(1, len(gold_indices))
    return {
        "precision_at_5": round(sum(precisions) / n, 4),
        "recall_at_5": round(sum(recalls) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
    }


def eval_bm25(
    test_pairs: list[dict[str, str]],
    corpus_texts: list[str],
    doc_id_to_idx: dict[str, int],
) -> dict[str, float]:
    tokenized = [tokenize(t) for t in corpus_texts]
    bm25 = BM25Okapi(tokenized)
    ranked_all: list[list[int]] = []
    gold_all: list[int] = []

    for p in test_pairs:
        scores = np.asarray(bm25.get_scores(tokenize(p["query"])), dtype=np.float32)
        ranked = np.argsort(scores)[::-1][:20].tolist()
        ranked_all.append(ranked)
        gold_all.append(doc_id_to_idx[p["doc_id"]])

    return evaluate_rankings(ranked_all, gold_all, k=5)


def eval_dense(
    model_name_or_path: str,
    test_pairs: list[dict[str, str]],
    corpus_texts: list[str],
    doc_id_to_idx: dict[str, int],
) -> dict[str, float]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name_or_path, device="cpu")
    corpus_emb = np.asarray(
        model.encode(corpus_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )
    query_texts = [p["query"] for p in test_pairs]
    query_emb = np.asarray(
        model.encode(query_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )
    sims = query_emb @ corpus_emb.T
    ranked_all = [np.argsort(row)[::-1][:20].tolist() for row in sims]
    gold_all = [doc_id_to_idx[p["doc_id"]] for p in test_pairs]
    return evaluate_rankings(ranked_all, gold_all, k=5)


def finetune_biencoder(
    base_model: str,
    train_pairs: list[dict[str, str]],
    output_dir: Path,
    epochs: int = 2,
) -> None:
    from sentence_transformers import InputExample, SentenceTransformer, losses
    from torch.utils.data import DataLoader

    model = SentenceTransformer(base_model, device="cpu")
    examples = [InputExample(texts=[p["query"], p["doc_text"]]) for p in train_pairs]
    loader = DataLoader(examples, shuffle=True, batch_size=16)
    loss_fn = losses.MultipleNegativesRankingLoss(model=model)

    warmup_steps = max(1, int(len(loader) * epochs * 0.1))
    output_dir.mkdir(parents=True, exist_ok=True)
    model.fit(
        train_objectives=[(loader, loss_fn)],
        epochs=epochs,
        warmup_steps=warmup_steps,
        show_progress_bar=True,
    )
    model.save(str(output_dir))


def run_train_and_eval(settings: Settings | None = None, epochs: int = 2) -> dict[str, Any]:
    cfg = settings or get_settings()
    ddb = DocumentStore(cfg)
    docs = ddb.get_all()
    if not docs:
        raise RuntimeError("No documents found. Run download_datasets.py and ingest.py first.")

    corpus_texts = [f"{d.get('title', '')}. {d.get('content', '')}" for d in docs]
    doc_id_to_idx = {d["doc_id"]: i for i, d in enumerate(docs)}

    pairs = build_query_doc_pairs(docs, seed=42)
    datasets_col = [p["source_dataset"] for p in pairs]
    train_pairs, test_pairs = train_test_split(
        pairs,
        test_size=0.2,
        random_state=42,
        stratify=datasets_col,
    )

    print(f"Total pairs: {len(pairs)} | Train: {len(train_pairs)} | Held-out Test: {len(test_pairs)}")

    print("1/3 Evaluating BM25 baseline...")
    bm25_metrics = eval_bm25(test_pairs, corpus_texts, doc_id_to_idx)

    print(f"2/3 Evaluating Pretrained ({cfg.embedding_model_name})...")
    pretrained_metrics = eval_dense(cfg.embedding_model_name, test_pairs, corpus_texts, doc_id_to_idx)

    ft_dir = Path(cfg.finetuned_model_dir)
    print(f"3/3 Fine-tuning Bi-Encoder on train split ({epochs} epochs) -> {ft_dir}...")
    finetune_biencoder(cfg.embedding_model_name, train_pairs, ft_dir, epochs=epochs)

    print("Evaluating Fine-tuned model on held-out test split...")
    finetuned_metrics = eval_dense(str(ft_dir), test_pairs, corpus_texts, doc_id_to_idx)

    report = {
        "corpus_size": len(docs),
        "train_pairs": len(train_pairs),
        "test_pairs": len(test_pairs),
        "base_model": cfg.embedding_model_name,
        "epochs": epochs,
        "metrics": {
            "bm25": bm25_metrics,
            "pretrained": pretrained_metrics,
            "finetuned": finetuned_metrics,
        },
    }

    out_path = Path(cfg.index_dir) / "eval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    report = run_train_and_eval()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
