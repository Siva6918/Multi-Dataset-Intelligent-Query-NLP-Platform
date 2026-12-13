"""Pydantic request and response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500, description="Plain-English natural language query")
    dataset_filter: str | None = Field(
        default=None,
        max_length=64,
        description="Optional dataset slug filter (e.g. clinical_trials, openfda, medquad, pubmedqa, disease_symptoms)",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Number of ranked results to return")
    alpha: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional semantic vs BM25 fusion weight (1.0 = pure semantic, 0.0 = pure BM25)",
    )
    include_structured: bool = Field(
        default=True,
        description="Whether to enrich results with structured MySQL/SQLite attributes",
    )

    @field_validator("query")
    @classmethod
    def sanitize_query(cls, v: str) -> str:
        cleaned = " ".join(v.strip().split())
        if len(cleaned) < 2:
            raise ValueError("Query must contain at least 2 non-whitespace characters.")
        return cleaned


class ScoreBreakdown(BaseModel):
    hybrid_score: float
    semantic_score: float
    bm25_score: float
    confidence: float


class StructuredRecordOut(BaseModel):
    doc_id: str
    source_dataset: str
    record_type: str
    entity_name: str
    status_or_phase: str


class QueryResultItem(BaseModel):
    rank: int
    doc_id: str
    title: str
    snippet: str
    source_dataset: str
    record_type: str
    license: str
    source_url: str
    scores: ScoreBreakdown
    structured: StructuredRecordOut | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    query: str
    alpha_used: float
    backend: str
    latency_ms: float
    total_candidates: int
    results: list[QueryResultItem]


class DatasetStatsItem(BaseModel):
    source_dataset: str
    record_type: str
    license: str
    document_count: int
    structured_count: int


class DatasetsResponse(BaseModel):
    total_documents: int
    total_structured_records: int
    datasets: list[DatasetStatsItem]


class HealthResponse(BaseModel):
    status: str
    environment: str
    structured_db: str
    document_db: str
    index_loaded: bool
    indexed_documents: int
    onnx_enabled: bool
