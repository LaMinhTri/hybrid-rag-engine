"""Environment and hyperparameter configuration for Hybrid RAG Engine."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

# Load .env from project root if present without overriding explicit env vars
load_dotenv(override=False)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


class Settings(BaseModel):
    """Application settings loaded from environment variables."""

    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-3.8-flash")

    qdrant_path: str = Field(default="./qdrant_data")
    qdrant_collection: str = Field(default="hybrid_rag_chunks")
    embedding_model: str = Field(default="BAAI/bge-small-en")

    data_dir: str = Field(default="./data")
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=160, ge=0)

    rrf_k: int = Field(default=60, gt=0)
    default_top_k: int = Field(default=5, ge=1, le=50)
    candidate_multiplier: int = Field(default=3, ge=1, le=20)

    generation_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=64, le=8192)

    @model_validator(mode="after")
    def validate_chunk_bounds(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be strictly smaller "
                f"than chunk_size ({self.chunk_size})."
            )
        return self

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @classmethod
    def from_env(cls) -> "Settings":
        """Construct Settings from process environment variables."""
        api_key = os.getenv("GEMINI_API_KEY") or None
        if api_key is not None and api_key.strip() in {"", "your_gemini_api_key_here"}:
            api_key = None

        return cls(
            gemini_api_key=api_key,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
            or "gemini-3.8-flash",
            qdrant_path=os.getenv("QDRANT_PATH", "./qdrant_data").strip()
            or "./qdrant_data",
            qdrant_collection=os.getenv("QDRANT_COLLECTION", "hybrid_rag_chunks").strip()
            or "hybrid_rag_chunks",
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en").strip()
            or "BAAI/bge-small-en",
            data_dir=os.getenv("DATA_DIR", "./data").strip() or "./data",
            chunk_size=_env_int("CHUNK_SIZE", 800),
            chunk_overlap=_env_int("CHUNK_OVERLAP", 160),
            rrf_k=_env_int("RRF_K", 60),
            default_top_k=_env_int("DEFAULT_TOP_K", 5),
            candidate_multiplier=_env_int("CANDIDATE_MULTIPLIER", 3),
            generation_temperature=_env_float("GENERATION_TEMPERATURE", 0.1),
            max_output_tokens=_env_int("MAX_OUTPUT_TOKENS", 1024),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings.from_env()
