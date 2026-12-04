"""Centralized application settings for TruthGuard."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from src.llm.model_config import LLMConfig, get_llm_config

# Project root directory: e:\PROJECTS\Virtusa-Jatayu
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env file if present (does not overwrite existing OS environment variables)
load_dotenv(BASE_DIR / ".env")


class AppSettings(BaseModel):
    """Application-wide configuration for paths, ingestion, retrieval, and LLM."""

    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    uploads_dir: Path = BASE_DIR / "data" / "uploads"
    sample_docs_dir: Path = BASE_DIR / "data" / "sample_documents"
    processed_dir: Path = BASE_DIR / "data" / "processed"
    evaluation_dir: Path = BASE_DIR / "data" / "evaluation"
    chroma_dir: Path = BASE_DIR / "data" / "chroma_db"
    db_path: Path = BASE_DIR / "data" / "truthguard.db"
    logs_dir: Path = BASE_DIR / "logs"

    # Security and upload constraints
    max_upload_mb: int = Field(
        default_factory=lambda: int(os.getenv("TRUTHGUARD_MAX_UPLOAD_MB", "20")),
        ge=1,
        le=100,
    )
    allowed_extensions: tuple[str, ...] = (".pdf", ".txt")

    # Chunking and retrieval defaults
    chunk_size: int = 500
    chunk_overlap: int = 75
    retrieval_top_k: int = 6
    semantic_weight: float = 0.6
    keyword_weight: float = 0.4
    # Empirically validated on all-MiniLM-L6-v2 + BM25Okapi across eval + off-topic queries:
    # Off-topic semantic hits peak around ~0.43; relevant hits start >=0.51 without strong BM25.
    min_semantic_relevance: float = 0.48
    min_combined_relevance: float = 0.28
    min_bm25_raw_score: float = 1.0
    embedding_model: str = Field(
        default_factory=lambda: os.getenv("TRUTHGUARD_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )

    # Logging
    log_level: str = Field(
        default_factory=lambda: os.getenv("TRUTHGUARD_LOG_LEVEL", "INFO")
    )

    # Centralized LLM settings
    llm: LLMConfig = Field(default_factory=get_llm_config)

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.uploads_dir,
            self.sample_docs_dir,
            self.processed_dir,
            self.evaluation_dir,
            self.chroma_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return a cached AppSettings instance."""
    return AppSettings()
