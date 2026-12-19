"""
All configuration in one place, read from environment variables or `.env`.

Every module reads its settings from `get_settings()` instead of calling
`os.getenv` itself, so names and defaults are defined once. See `.env.example`.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_CHAT_MODEL = "google/gemma-4-31b-it:free"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM (OpenRouter)
    openrouter_api_key: str = ""
    openrouter_model: str = DEFAULT_CHAT_MODEL
    llm_timeout_seconds: float = Field(default=25.0, gt=0)
    site_url: str = "http://localhost:8000"
    site_name: str = "Multi-PDF-RAG"

    # Embeddings (Hugging Face Inference API)
    hf_token: str = ""
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Vector store and workspaces
    chroma_db_path: str = "data/chroma_db"
    workspace_ttl_hours: float = Field(default=24.0, gt=0)

    # Upload limits
    max_upload_mb: float = Field(default=10.0, gt=0)
    max_pdf_pages: int = Field(default=200, ge=1)
    max_docs_per_workspace: int = Field(default=5, ge=1)

    # Chunking and retrieval
    chunk_size: int = Field(default=300, ge=50)
    chunk_overlap: int = Field(default=0, ge=0)
    top_k: int = Field(default=6, ge=1, le=20)
    similarity_threshold: float = Field(default=0.35, ge=0.0, le=1.0)

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


@lru_cache
def get_settings() -> Settings:
    return Settings()
