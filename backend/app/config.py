"""Application configuration loaded from environment variables."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:3000,http://localhost:8080,http://127.0.0.1:8080"

    # MySQL / SQLite fallback
    use_sqlite_fallback: bool = True
    sqlite_path: str = str(ROOT_DIR / "data" / "structured.db")
    mysql_host: str = "localhost"
    mysql_port: int = 3306
    mysql_user: str = "nlp_user"
    mysql_password: str = "changeme_in_production"
    mysql_database: str = "nlp_platform"

    # MongoDB / JSON-backed mongomock fallback
    use_mongo_fallback: bool = True
    mongo_fallback_path: str = str(ROOT_DIR / "data" / "mongo_store.json")
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_database: str = "nlp_platform"

    # NLP & Index
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    finetuned_model_dir: str = str(ROOT_DIR / "models" / "finetuned-minilm")
    onnx_model_dir: str = str(ROOT_DIR / "models" / "onnx-minilm")
    use_onnx: bool = True
    hybrid_alpha: float = 0.65
    index_dir: str = str(ROOT_DIR / "data" / "index")
    top_k_default: int = 5

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def sqlalchemy_url(self) -> str:
        if self.use_sqlite_fallback:
            db_path = Path(self.sqlite_path)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{db_path.as_posix()}"
        return (
            f"mysql+pymysql://{self.mysql_user}:{self.mysql_password}"
            f"@{self.mysql_host}:{self.mysql_port}/{self.mysql_database}?charset=utf8mb4"
        )


def get_settings() -> Settings:
    return Settings()
