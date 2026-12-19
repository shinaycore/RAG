import json
import time
from pathlib import Path

import numpy as np
from huggingface_hub import InferenceClient

from config.logger import get_logger
from src.config import get_settings
from src.models import Chunk

log = get_logger(__name__)

# HTTP statuses worth retrying: rate limiting and temporary server problems.
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _is_retryable(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status is not None:
        return status in RETRYABLE_STATUS
    return "timeout" in type(exc).__name__.lower()


class Embedder:
    """
    Embeds text with a sentence-embedding model.

    Texts are sent in batches of `batch_size` per request, with retries and
    exponential backoff on rate limits and temporary errors. Queries get the
    model's `query_prefix`; documents do not.
    """

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int | None = None,
        token: str | None = None,
        query_prefix: str | None = None,
        max_retries: int = 3,
        retry_wait_seconds: float = 1.0,
    ):
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.batch_size = batch_size or settings.embedding_batch_size
        self.query_prefix = settings.embedding_query_prefix if query_prefix is None else query_prefix
        self.max_retries = max_retries
        self.retry_wait_seconds = retry_wait_seconds
        token = settings.hf_token if token is None else token
        # The HF Inference API rejects requests without a token (HTTP 401).
        self._client = InferenceClient(token=token or None)

        log.info(
            f"Embedder initialized (model={self.model_name}, batch_size={self.batch_size}, "
            f"query_prefix={'on' if self.query_prefix else 'off'}, backend=HF Inference API)"
        )

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """One request for a list of texts. Override to use another backend."""
        result = np.asarray(self._client.feature_extraction(texts, model=self.model_name))
        if result.ndim == 1:
            result = result[None, :]
        if result.ndim != 2 or result.shape[0] != len(texts):
            raise ValueError(f"Unexpected embedding shape {result.shape} for {len(texts)} texts.")
        return result.tolist()

    def _embed_batch_with_retries(self, texts: list[str]) -> list[list[float]]:
        for attempt in range(self.max_retries + 1):
            try:
                return self._embed_batch(texts)
            except Exception as exc:
                if attempt == self.max_retries or not _is_retryable(exc):
                    raise
                wait = self.retry_wait_seconds * 2**attempt
                log.warning(f"Embedding request failed ({exc}); retrying in {wait:.1f}s")
                time.sleep(wait)
        raise AssertionError("unreachable")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embeds texts in batches; returns vectors in the same order."""
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            embeddings.extend(self._embed_batch_with_retries(texts[start : start + self.batch_size]))
        return embeddings

    def embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        """Embeds chunk texts, in the same order as the chunks."""
        log.info(f"Embedding {len(chunks)} chunks in batches of {self.batch_size}")
        embeddings = self.embed_texts([chunk.text for chunk in chunks])
        log.info(f"Generated {len(embeddings)} embeddings")
        return embeddings

    def embed_query(self, query: str) -> list[float]:
        """Embeds a search query, with the model's query prefix."""
        return self.embed_queries([query])[0]

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        """Embeds several search queries in one request, with the query prefix."""
        return self.embed_texts([self.query_prefix + q for q in queries])

    def save_embeddings(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        output_path: str | Path,
    ) -> None:
        save_embeddings_to_json(chunks, embeddings, output_path)


def save_embeddings_to_json(
    chunks: list[Chunk],
    embeddings: list[list[float]],
    output_path: str | Path,
) -> None:
    """
    Saves embeddings to a JSON file, paired with their chunk_id for traceability.
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    records = [
        {"chunk_id": chunk.chunk_id, "embedding": embedding}
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    log.info(f"Saved {len(records)} embeddings to {output_file}")
