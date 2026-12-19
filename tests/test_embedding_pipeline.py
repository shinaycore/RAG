"""Embedder (with a fake Hugging Face client) and the ingestion pipeline."""

import numpy as np

from conftest import TRANSFORMER_PDF, FakeEmbedder, make_pdf
from src.chunker import TextChunker
from src.embedding import Embedder
from src.models import Chunk
from src.pipeline import IngestionPipeline
from src.vector_store import VectorStore


class FakeInferenceClient:
    def __init__(self):
        self.calls = []

    def feature_extraction(self, text, model):
        self.calls.append((text, model))
        return np.array([float(len(text)), 1.0])


def test_embedder_sends_each_text_to_the_configured_model():
    embedder = Embedder(model_name="BAAI/bge-small-en-v1.5", token="")
    embedder._client = FakeInferenceClient()
    vectors = embedder.embed_chunks([Chunk(text="abc", page_number=1, source="a"), Chunk("hello", 1, "a")])
    assert vectors == [[3.0, 1.0], [5.0, 1.0]]
    assert embedder.embed_query("hi") == [2.0, 1.0]
    assert {m for _, m in embedder._client.calls} == {"BAAI/bge-small-en-v1.5"}
    assert embedder.embed_texts([]) == []


def test_embedder_passes_the_token_to_the_hf_client():
    assert Embedder(token="hf_secret")._client.token == "hf_secret"
    assert Embedder(token="")._client.token is None


def make_pipeline(tmp_path, embedder=None):
    return IngestionPipeline(
        chunker=TextChunker(chunk_size=300),
        embedder=embedder or FakeEmbedder(),
        vector_store=VectorStore(persist_directory=str(tmp_path / "db")),
    )


def test_ingest_extracts_chunks_embeds_and_stores(tmp_path):
    embedder = FakeEmbedder()
    pipeline = make_pipeline(tmp_path, embedder)
    result = pipeline.ingest_pdf(TRANSFORMER_PDF, filename="paper.pdf")
    assert (result.status, result.pages_count) == ("success", 2)
    assert result.chunks_count == embedder.texts_embedded > 0
    assert pipeline.get_stats()["documents"] == {"paper.pdf": result.chunks_count}


def test_duplicate_is_skipped_unless_overwrite(tmp_path):
    pipeline = make_pipeline(tmp_path)
    first = pipeline.ingest_pdf(TRANSFORMER_PDF, filename="paper.pdf")
    assert pipeline.ingest_pdf(TRANSFORMER_PDF, filename="paper.pdf").status == "skipped"
    again = pipeline.ingest_pdf(TRANSFORMER_PDF, filename="paper.pdf", overwrite=True)
    assert again.status == "success"
    assert pipeline.get_stats()["total_chunks"] == first.chunks_count


def test_document_without_usable_text_fails_cleanly(tmp_path):
    result = make_pipeline(tmp_path).ingest_pdf(make_pdf(["p. 1"]), filename="empty.pdf")
    assert result.status == "failed"
    assert "0 text chunks" in result.error_message


def test_embedding_errors_are_reported_not_raised(tmp_path):
    class BrokenEmbedder(FakeEmbedder):
        def embed_texts(self, texts):
            raise RuntimeError("HF API down")

    result = make_pipeline(tmp_path, BrokenEmbedder()).ingest_pdf(TRANSFORMER_PDF, filename="p.pdf")
    assert result.status == "failed"
    assert "HF API down" in result.error_message


def test_ingest_multiple_accepts_paths_and_bytes(tmp_path):
    path = tmp_path / "disk.pdf"
    path.write_bytes(TRANSFORMER_PDF)
    results = make_pipeline(tmp_path).ingest_multiple_pdfs([path, (TRANSFORMER_PDF, "mem.pdf")])
    assert [(r.source, r.status) for r in results] == [("disk.pdf", "success"), ("mem.pdf", "success")]
