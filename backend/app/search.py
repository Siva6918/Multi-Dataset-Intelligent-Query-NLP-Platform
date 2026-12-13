"""Hybrid search engine combining BM25 lexical ranking and ONNX-accelerated semantic embeddings."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from backend.app.config import Settings
from backend.app.db import DocumentStore, StructuredDB

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class OnnxTextEncoder:
    """Lightweight ONNX Runtime encoder with mean pooling and L2 normalization."""

    def __init__(self, model_dir: Path) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        quantized = model_dir / "model_quantized.onnx"
        standard = model_dir / "model.onnx"
        onnx_path = quantized if quantized.exists() else standard
        if not onnx_path.exists():
            raise FileNotFoundError(f"No ONNX model found in {model_dir}")

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def encode(self, texts: list[str]) -> np.ndarray:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="np",
        )
        ort_inputs = {k: v for k, v in encoded.items() if k in self.input_names}
        outputs = self.session.run(None, ort_inputs)
        token_embeddings = outputs[0]  # (batch, seq_len, hidden)
        attention_mask = encoded["attention_mask"][:, :, None].astype(np.float32)
        summed = (token_embeddings * attention_mask).sum(axis=1)
        counts = np.clip(attention_mask.sum(axis=1), a_min=1e-9, a_max=None)
        pooled = summed / counts
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return (pooled / np.clip(norms, a_min=1e-9, a_max=None)).astype(np.float32)


class HybridSearchEngine:
    """Loads offline BM25 + embedding index and serves low-latency hybrid queries."""

    def __init__(self, settings: Settings, structured_db: StructuredDB, doc_store: DocumentStore) -> None:
        self.settings = settings
        self.structured_db = structured_db
        self.doc_store = doc_store
        self.index_dir = Path(settings.index_dir)

        self.doc_ids: list[str] = []
        self.doc_datasets: list[str] = []
        self.embeddings: np.ndarray | None = None
        self.bm25: BM25Okapi | None = None
        self.encoder: Any = None
        self.encoder_backend: str = "uninitialized"
        self.is_loaded: bool = False

    def load(self) -> bool:
        emb_path = self.index_dir / "embeddings.npy"
        ids_path = self.index_dir / "doc_ids.json"
        bm25_path = self.index_dir / "bm25_corpus.json"
        ds_path = self.index_dir / "doc_datasets.json"

        if not (emb_path.exists() and ids_path.exists() and bm25_path.exists()):
            self.is_loaded = False
            return False

        self.embeddings = np.load(emb_path).astype(np.float32)
        self.doc_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        tokenized_corpus = json.loads(bm25_path.read_text(encoding="utf-8"))
        self.bm25 = BM25Okapi(tokenized_corpus)
        if ds_path.exists():
            self.doc_datasets = json.loads(ds_path.read_text(encoding="utf-8"))
        else:
            self.doc_datasets = [""] * len(self.doc_ids)

        onnx_dir = Path(self.settings.onnx_model_dir)
        if self.settings.use_onnx and onnx_dir.exists():
            try:
                self.encoder = OnnxTextEncoder(onnx_dir)
                self.encoder_backend = "onnx_quantized"
            except (FileNotFoundError, OSError, RuntimeError, ImportError):
                self._load_st_encoder()
        else:
            self._load_st_encoder()

        self.is_loaded = True
        return True

    def _load_st_encoder(self) -> None:
        from sentence_transformers import SentenceTransformer

        ft_dir = Path(self.settings.finetuned_model_dir)
        model_name = str(ft_dir) if ft_dir.exists() else self.settings.embedding_model_name
        self.encoder = SentenceTransformer(model_name, device="cpu")
        self.encoder_backend = "sentence_transformers_cpu"

    def encode_query(self, query: str) -> np.ndarray:
        if isinstance(self.encoder, OnnxTextEncoder):
            return self.encoder.encode([query])[0]
        vec = self.encoder.encode([query], normalize_embeddings=True)
        return np.asarray(vec[0], dtype=np.float32)

    def search(
        self,
        query: str,
        top_k: int = 5,
        dataset_filter: str | None = None,
        alpha: float | None = None,
        include_structured: bool = True,
    ) -> dict[str, Any]:
        if not self.is_loaded or self.embeddings is None or self.bm25 is None:
            raise RuntimeError("Search index is not loaded. Run scripts/build_index.py first.")

        t0 = time.perf_counter()
        alpha_used = self.settings.hybrid_alpha if alpha is None else alpha

        # 1. Semantic cosine similarity
        q_vec = self.encode_query(query)
        sem_raw = self.embeddings @ q_vec
        sem_scores = np.clip(sem_raw, 0.0, 1.0)

        # 2. BM25 lexical scores (min-max normalized)
        q_tokens = tokenize(query)
        bm25_raw = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float32)
        bm25_max = float(bm25_raw.max()) if bm25_raw.size > 0 else 0.0
        bm25_scores = bm25_raw / bm25_max if bm25_max > 0.0 else np.zeros_like(bm25_raw)

        # 3. Hybrid fusion
        hybrid_scores = alpha_used * sem_scores + (1.0 - alpha_used) * bm25_scores

        # 4. Optional dataset filter
        if dataset_filter:
            mask = np.array([ds == dataset_filter for ds in self.doc_datasets], dtype=bool)
            candidate_indices = np.where(mask)[0]
        else:
            candidate_indices = np.arange(len(self.doc_ids))

        total_candidates = len(candidate_indices)
        if total_candidates == 0:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "query": query,
                "alpha_used": alpha_used,
                "backend": self.encoder_backend,
                "latency_ms": latency_ms,
                "total_candidates": 0,
                "results": [],
            }

        cand_scores = hybrid_scores[candidate_indices]
        k = min(top_k, total_candidates)
        top_local = np.argsort(cand_scores)[::-1][:k]
        top_indices = candidate_indices[top_local]

        top_doc_ids = [self.doc_ids[int(i)] for i in top_indices]
        docs_map = self.doc_store.get_by_doc_ids(top_doc_ids)
        struct_map = self.structured_db.get_by_doc_ids(top_doc_ids) if include_structured else {}

        results: list[dict[str, Any]] = []
        for rank_idx, idx in enumerate(top_indices, start=1):
            i = int(idx)
            doc_id = self.doc_ids[i]
            doc = docs_map.get(doc_id, {})
            content = doc.get("content", "")
            snippet = content[:360] + ("..." if len(content) > 360 else "")
            h_score = float(hybrid_scores[i])
            results.append(
                {
                    "rank": rank_idx,
                    "doc_id": doc_id,
                    "title": doc.get("title", doc_id),
                    "snippet": snippet,
                    "source_dataset": doc.get("source_dataset", self.doc_datasets[i]),
                    "record_type": doc.get("record_type", "unknown"),
                    "license": doc.get("license", "Unknown"),
                    "source_url": doc.get("source_url", ""),
                    "scores": {
                        "hybrid_score": round(h_score, 4),
                        "semantic_score": round(float(sem_scores[i]), 4),
                        "bm25_score": round(float(bm25_scores[i]), 4),
                        "confidence": round(min(100.0, max(0.0, h_score * 100.0)), 1),
                    },
                    "structured": struct_map.get(doc_id),
                    "metadata": doc.get("metadata", {}),
                }
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "query": query,
            "alpha_used": alpha_used,
            "backend": self.encoder_backend,
            "latency_ms": latency_ms,
            "total_candidates": total_candidates,
            "results": results,
        }
