"""Database connectors for structured (MySQL / SQLite) and unstructured (MongoDB / JSON fallback) storage."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pymongo import MongoClient
from sqlalchemy import DateTime, Integer, String, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from backend.app.config import Settings


class Base(DeclarativeBase):
    pass


class StructuredRecord(Base):
    """Normalized structured metadata stored in MySQL (or SQLite fallback)."""

    __tablename__ = "structured_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    source_dataset: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    record_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    entity_name: Mapped[str] = mapped_column(String(256), index=True, nullable=False)
    status_or_phase: Mapped[str] = mapped_column(String(128), nullable=False, default="N/A")
    license: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), nullable=False
    )


class StructuredDB:
    """Parameterized SQLAlchemy repository for MySQL / SQLite."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        connect_args = {"check_same_thread": False} if settings.use_sqlite_fallback else {}
        self.engine = create_engine(
            settings.sqlalchemy_url,
            pool_pre_ping=True,
            connect_args=connect_args,
        )
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)
        self.backend_name = "sqlite_fallback" if settings.use_sqlite_fallback else "mysql"

    def init_schema(self) -> None:
        Base.metadata.create_all(bind=self.engine)

    def replace_all(self, records: list[dict[str, Any]]) -> int:
        self.init_schema()
        with self.SessionLocal() as session:
            session.query(StructuredRecord).delete()
            objs = [
                StructuredRecord(
                    doc_id=r["doc_id"],
                    source_dataset=r["source_dataset"],
                    record_type=r["record_type"],
                    title=r["title"][:512],
                    entity_name=r["entity_name"][:256],
                    status_or_phase=r.get("status_or_phase", "N/A")[:128],
                    license=r["license"][:128],
                )
                for r in records
            ]
            session.bulk_save_objects(objs)
            session.commit()
            return len(objs)

    def get_by_doc_ids(self, doc_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not doc_ids:
            return {}
        with self.SessionLocal() as session:
            stmt = select(StructuredRecord).where(StructuredRecord.doc_id.in_(doc_ids))
            rows = session.scalars(stmt).all()
            return {
                row.doc_id: {
                    "doc_id": row.doc_id,
                    "source_dataset": row.source_dataset,
                    "record_type": row.record_type,
                    "entity_name": row.entity_name,
                    "status_or_phase": row.status_or_phase,
                }
                for row in rows
            }

    def count_by_dataset(self) -> dict[str, int]:
        with self.SessionLocal() as session:
            stmt = select(StructuredRecord.source_dataset, func.count(StructuredRecord.id)).group_by(
                StructuredRecord.source_dataset
            )
            return {ds: int(cnt) for ds, cnt in session.execute(stmt).all()}

    def total_count(self) -> int:
        with self.SessionLocal() as session:
            return int(session.scalar(select(func.count(StructuredRecord.id))) or 0)


class DocumentStore:
    """MongoDB repository with persistent local JSON fallback for dev without a Mongo daemon."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.use_fallback = settings.use_mongo_fallback
        self.fallback_path = Path(settings.mongo_fallback_path)
        self.backend_name = "json_mongo_fallback" if self.use_fallback else "mongodb"
        self._client: MongoClient | None = None

    def _get_collection(self):
        if self._client is None:
            self._client = MongoClient(self.settings.mongodb_uri, serverSelectionTimeoutMS=5000)
        db = self._client[self.settings.mongodb_database]
        return db["documents"]

    def _load_fallback(self) -> list[dict[str, Any]]:
        if not self.fallback_path.exists():
            return []
        return json.loads(self.fallback_path.read_text(encoding="utf-8"))

    def _save_fallback(self, docs: list[dict[str, Any]]) -> None:
        self.fallback_path.parent.mkdir(parents=True, exist_ok=True)
        self.fallback_path.write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")

    def replace_all(self, docs: list[dict[str, Any]]) -> int:
        if self.use_fallback:
            self._save_fallback(docs)
            return len(docs)
        col = self._get_collection()
        col.delete_many({})
        if docs:
            col.insert_many(docs)
        return len(docs)

    def get_all(self, source_dataset: str | None = None) -> list[dict[str, Any]]:
        if self.use_fallback:
            docs = self._load_fallback()
            if source_dataset:
                return [d for d in docs if d.get("source_dataset") == source_dataset]
            return docs
        col = self._get_collection()
        query = {"source_dataset": source_dataset} if source_dataset else {}
        return list(col.find(query, {"_id": 0}))

    def get_by_doc_ids(self, doc_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not doc_ids:
            return {}
        if self.use_fallback:
            wanted = set(doc_ids)
            return {d["doc_id"]: d for d in self._load_fallback() if d["doc_id"] in wanted}
        col = self._get_collection()
        docs = col.find({"doc_id": {"$in": doc_ids}}, {"_id": 0})
        return {d["doc_id"]: d for d in docs}

    def stats_by_dataset(self) -> list[dict[str, Any]]:
        docs = self.get_all()
        grouped: dict[str, dict[str, Any]] = {}
        for d in docs:
            ds = d["source_dataset"]
            if ds not in grouped:
                grouped[ds] = {
                    "source_dataset": ds,
                    "record_type": d["record_type"],
                    "license": d["license"],
                    "document_count": 0,
                }
            grouped[ds]["document_count"] += 1
        return list(grouped.values())

    def total_count(self) -> int:
        if self.use_fallback:
            return len(self._load_fallback())
        return int(self._get_collection().count_documents({}))
