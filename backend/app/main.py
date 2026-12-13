"""FastAPI application entrypoint for the Multi-Dataset Intelligent Query & NLP Platform."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.config import ROOT_DIR, Settings, get_settings
from backend.app.db import DocumentStore, StructuredDB
from backend.app.schemas import (
    DatasetsResponse,
    DatasetStatsItem,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from backend.app.search import HybridSearchEngine


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        sdb = StructuredDB(cfg)
        sdb.init_schema()
        ddb = DocumentStore(cfg)
        engine = HybridSearchEngine(cfg, sdb, ddb)
        engine.load()

        app.state.settings = cfg
        app.state.structured_db = sdb
        app.state.doc_store = ddb
        app.state.search_engine = engine
        yield

    app = FastAPI(
        title="Multi-Dataset Intelligent Query & NLP Platform",
        description="Plain-English hybrid semantic + BM25 search across 5 heterogeneous healthcare datasets.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list or ["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health(request: Request) -> HealthResponse:
        engine: HybridSearchEngine = request.app.state.search_engine
        sdb: StructuredDB = request.app.state.structured_db
        ddb: DocumentStore = request.app.state.doc_store
        return HealthResponse(
            status="ok",
            environment=cfg.app_env,
            structured_db=sdb.backend_name,
            document_db=ddb.backend_name,
            index_loaded=engine.is_loaded,
            indexed_documents=len(engine.doc_ids),
            onnx_enabled=engine.encoder_backend == "onnx_quantized",
        )

    @app.post("/api/query", response_model=QueryResponse, tags=["Search"])
    def query_platform(payload: QueryRequest, request: Request) -> QueryResponse:
        engine: HybridSearchEngine = request.app.state.search_engine
        if not engine.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="Search index is not built yet. Run scripts/build_index.py first.",
            )
        result = engine.search(
            query=payload.query,
            top_k=payload.top_k,
            dataset_filter=payload.dataset_filter,
            alpha=payload.alpha,
            include_structured=payload.include_structured,
        )
        return QueryResponse(**result)

    @app.get("/api/datasets", response_model=DatasetsResponse, tags=["Metadata"])
    def list_datasets(request: Request) -> DatasetsResponse:
        sdb: StructuredDB = request.app.state.structured_db
        ddb: DocumentStore = request.app.state.doc_store
        doc_stats = ddb.stats_by_dataset()
        struct_counts = sdb.count_by_dataset()

        items = [
            DatasetStatsItem(
                source_dataset=item["source_dataset"],
                record_type=item["record_type"],
                license=item["license"],
                document_count=item["document_count"],
                structured_count=struct_counts.get(item["source_dataset"], 0),
            )
            for item in sorted(doc_stats, key=lambda x: x["source_dataset"])
        ]
        return DatasetsResponse(
            total_documents=sum(i.document_count for i in items),
            total_structured_records=sum(i.structured_count for i in items),
            datasets=items,
        )

    @app.get("/api/record/{doc_id}", tags=["Metadata"])
    def get_record(doc_id: str, request: Request) -> dict[str, Any]:
        if not doc_id or len(doc_id) > 128:
            raise HTTPException(status_code=400, detail="Invalid document ID.")
        ddb: DocumentStore = request.app.state.doc_store
        sdb: StructuredDB = request.app.state.structured_db
        docs = ddb.get_by_doc_ids([doc_id])
        if doc_id not in docs:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        structured = sdb.get_by_doc_ids([doc_id]).get(doc_id)
        return {"document": docs[doc_id], "structured": structured}

    frontend_dir = ROOT_DIR / "frontend"
    if frontend_dir.exists() and (frontend_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app


app = create_app()
