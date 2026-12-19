import json
from pathlib import Path

from huggingface_hub import InferenceClient

from config.logger import get_logger
from src.config import get_settings
from src.models import Chunk

log = get_logger(__name__)


class Embedder:
    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int = 32,
        token: str | None = None,
    ):
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.batch_size = batch_size
        token = settings.hf_token if token is None else token
        # Without a token the HF Inference API is heavily rate-limited.
        self._client = InferenceClient(token=token or None)

        log.info(
            f"Embedder initialized (model={self.model_name}, batch_size={batch_size}, backend=HF Inference API)"
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Generates embeddings for a list of strings via the HF Inference API.
        """
        if not texts:
            return []
        embeddings = [self._client.feature_extraction(text, model=self.model_name).tolist() for text in texts]
        return embeddings

    def embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        """
        Generates embeddings for a list of chunks.
        Returns a list of embedding vectors, in the same order as the input chunks.
        """
        log.info(f"Embedding {len(chunks)} chunks")
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embed_texts(texts)
        log.info(f"Generated {len(embeddings)} embeddings")
        return embeddings

    def embed_query(self, query: str) -> list[float]:
        """
        Generates an embedding vector for a single query string.
        """
        return self._client.feature_extraction(query, model=self.model_name).tolist()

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
