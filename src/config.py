"""
All configuration in one place, read from environment variables or `.env`.

Every module reads its settings from `get_settings()` instead of calling
`os.getenv` itself, so names and defaults are defined once. See `.env.example`.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_CHAT_MODEL = "google/gemma-4-31b-it:free"

# BGE models are trained with this instruction in front of search queries
# (documents get no prefix). See the model card of BAAI/bge-small-en-v1.5.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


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
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    # Put in front of search queries. Set it to "" for a model that wants none.
    embedding_query_prefix: str = BGE_QUERY_PREFIX

    # Vector store and workspaces
    chroma_db_path: str = "data/chroma_db"
    workspace_ttl_hours: float = Field(default=24.0, gt=0)

    # Upload limits
    max_upload_mb: float = Field(default=10.0, gt=0)
    max_pdf_pages: int = Field(default=200, ge=1)
    max_docs_per_workspace: int = Field(default=5, ge=1)

    # Chunking and retrieval
    # Defaults chosen with the retrieval evaluation in eval/ (see eval/results.md).
    chunk_size: int = Field(default=200, ge=50)
    chunk_overlap: int = Field(default=40, ge=0)
    # Split each document as one text, so chunks can continue across pages.
    chunk_across_pages: bool = True
    top_k: int = Field(default=6, ge=1, le=20)
    # For a follow-up, also search with the previous question + the new one,
    # and alternate between the two result lists (see eval/results.md).
    use_previous_question: bool = True
    similarity_threshold: float = Field(default=0.6, ge=0.0, le=1.0)

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


@lru_cache
def get_settings() -> Settings:
    return Settings()
