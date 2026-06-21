"""Cấu hình tập trung (đọc .env, prefix RAG_)."""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    # Dữ liệu
    dataset: str = "th1nhng0/vietnamese-legal-documents"
    sample_size: int = Field(default=500, ge=10)
    storage_dir: Path = Path("storage")
    chroma_dir: Path = Path("storage/chroma")
    bm25_path: Path = Path("storage/bm25.pkl")
    graph_path: Path = Path("storage/graph.pkl")

    # Embedding
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"

    # Chunking / retrieval
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=200, ge=0)
    top_k: int = Field(default=5, ge=1, le=64)
    graph_max_hops: int = Field(default=2, ge=1, le=5)
    rrf_k: int = Field(default=60, ge=1)
    collection: str = "legal_chunks"

    # LLM (phase Agent — chưa dùng ở retrieval MVP)
    llm_provider: Literal["gemini"] = "gemini"
    gemini_model: str = "gemini-2.5-flash"
    google_api_key: str | None = Field(default=None, validation_alias="GOOGLE_API_KEY")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
