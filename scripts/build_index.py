"""Build offline BM25 + quantized ONNX embedding index and benchmark p95 query latency."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.config import Settings, get_settings
from backend.app.db import DocumentStore, StructuredDB
from backend.app.search import HybridSearchEngine, OnnxTextEncoder, tokenize


def export_and_quantize_onnx(source_model: str, onnx_dir: Path) -> Path:
    """Export transformer model to ONNX and apply dynamic INT8 quantization."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModel, AutoTokenizer

    onnx_dir.mkdir(parents=True, exist_ok=True)
    raw_onnx = onnx_dir / "model.onnx"
    quant_onnx = onnx_dir / "model_quantized.onnx"

    tokenizer = AutoTokenizer.from_pretrained(source_model)
    model = AutoModel.from_pretrained(source_model)
    model.eval()
    tokenizer.save_pretrained(str(onnx_dir))

    dummy = tokenizer("sample clinical query", return_tensors="pt", padding=True, truncation=True, max_length=64)
    input_names = ["input_ids", "attention_mask"]
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "seq_len"},
        "attention_mask": {0: "batch_size", 1: "seq_len"},
        "last_hidden_state": {0: "batch_size", 1: "seq_len"},
    }
    inputs = (dummy["input_ids"], dummy["attention_mask"])

    with torch.no_grad():
        torch.onnx.export(
            model,
            inputs,
            str(raw_onnx),
            input_names=input_names,
            output_names=["last_hidden_state"],
            dynamic_axes=dynamic_axes,
            opset_version=14,
            do_constant_folding=True,
        )

    quantize_dynamic(
        model_input=str(raw_onnx),
        model_output=str(quant_onnx),
        weight_type=QuantType.QInt8,
    )
    return quant_onnx


def benchmark_p95(engine: HybridSearchEngine, num_queries: int = 50) -> dict[str, Any]:
    sample_queries = [
        "clinical trials for breast cancer immunotherapy",
        "ibuprofen dosage and warnings for adults",
        "what are the symptoms of diabetes",
        "treatment options for hypertension and heart failure",
        "does metformin reduce cardiovascular risk",
        "symptoms of dengue fever and joint pain",
        "phase 3 randomized clinical trial vaccine",
        "side effects of acetaminophen liver toxicity",
        "causes of migraine headaches and nausea",
        "asthma inhaler bronchodilator indications",
    ]
    # Warmup
    for q in sample_queries[:3]:
        engine.search(q, top_k=5)

    latencies: list[float] = []
    for i in range(num_queries):
        q = sample_queries[i % len(sample_queries)]
        res = engine.search(q, top_k=5)
        latencies.append(float(res["latency_ms"]))

    arr = np.array(latencies, dtype=np.float64)
    return {
        "num_queries": num_queries,
        "backend": engine.encoder_backend,
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }


def build_index(settings: Settings | None = None, skip_onnx_export: bool = False) -> dict[str, Any]:
    cfg = settings or get_settings()
    ddb = DocumentStore(cfg)
    sdb = StructuredDB(cfg)
    docs = ddb.get_all()
    if not docs:
        raise RuntimeError("No documents found in DocumentStore. Run python -m backend.pipeline.ingest first.")

    ft_dir = Path(cfg.finetuned_model_dir)
    source_model = str(ft_dir) if ft_dir.exists() else cfg.embedding_model_name
    onnx_dir = Path(cfg.onnx_model_dir)

    if cfg.use_onnx and not skip_onnx_export:
        print(f"Exporting & INT8-quantizing {source_model} -> {onnx_dir}...", flush=True)
        quant_path = export_and_quantize_onnx(source_model, onnx_dir)
        print(f"  -> Quantized ONNX model saved: {quant_path} ({quant_path.stat().st_size / 1e6:.2f} MB)")

    if cfg.use_onnx and (onnx_dir / "model_quantized.onnx").exists():
        encoder = OnnxTextEncoder(onnx_dir)
        encode_fn = encoder.encode
        backend_label = "onnx_quantized"
    else:
        from sentence_transformers import SentenceTransformer

        st = SentenceTransformer(source_model, device="cpu")
        encode_fn = lambda batch: np.asarray(st.encode(batch, normalize_embeddings=True), dtype=np.float32)
        backend_label = "sentence_transformers_cpu"

    texts = [f"{d.get('title', '')}. {d.get('content', '')}" for d in docs]
    doc_ids = [d["doc_id"] for d in docs]
    doc_datasets = [d["source_dataset"] for d in docs]

    print(f"Encoding {len(texts)} documents using {backend_label}...", flush=True)
    t0 = time.perf_counter()
    batch_size = 32
    embs = []
    for i in range(0, len(texts), batch_size):
        embs.append(encode_fn(texts[i : i + batch_size]))
    embeddings = np.vstack(embs).astype(np.float32)
    encode_sec = round(time.perf_counter() - t0, 2)

    bm25_corpus = [tokenize(t) for t in texts]

    index_dir = Path(cfg.index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "embeddings.npy", embeddings)
    (index_dir / "doc_ids.json").write_text(json.dumps(doc_ids), encoding="utf-8")
    (index_dir / "doc_datasets.json").write_text(json.dumps(doc_datasets), encoding="utf-8")
    (index_dir / "bm25_corpus.json").write_text(json.dumps(bm25_corpus), encoding="utf-8")

    meta = {
        "built_at": datetime.now(UTC).isoformat(),
        "source_model": source_model,
        "backend": backend_label,
        "num_documents": len(doc_ids),
        "embedding_dim": int(embeddings.shape[1]),
        "encode_seconds": encode_sec,
    }
    (index_dir / "index_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    engine = HybridSearchEngine(cfg, sdb, ddb)
    engine.load()
    bench = benchmark_p95(engine, num_queries=50)
    (index_dir / "benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")

    return {"index": meta, "benchmark": bench}


def main() -> int:
    result = build_index()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
