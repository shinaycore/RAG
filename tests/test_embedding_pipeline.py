"""Embedder (with a fake Hugging Face client) and the ingestion pipeline."""

import hashlib

import numpy as np
import pytest

from conftest import TRANSFORMER_PDF, FakeEmbedder, make_pdf, transformer_pdf
from src.chunker import TextChunker
from src.embedding import Embedder
from src.models import Chunk
from src.pipeline import IngestionPipeline
from src.vector_store import VectorStore


class FakeHTTPError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.response = type("Response", (), {"status_code": status})()


class FakeInferenceClient:
    """Mimics feature_extraction: a list of texts in, one row per text out."""

    def __init__(self, failures=()):
        self.calls = []
        self.failures = list(failures)

    def feature_extraction(self, texts, model):
        self.calls.append((list(texts), model))
        if self.failures:
            raise self.failures.pop(0)
        return np.array([[float(len(t)), 1.0] for t in texts])


def make_embedder(batch_size=32, query_prefix="", failures=()):
    embedder = Embedder(
        model_name="BAAI/bge-small-en-v1.5", token="", batch_size=batch_size, query_prefix=query_prefix
    )
    embedder._client = FakeInferenceClient(failures)
    embedder.retry_wait_seconds = 0
    return embedder


def test_embedder_sends_texts_in_batches_and_keeps_order():
    embedder = make_embedder(batch_size=2)
    chunks = [Chunk(text="a" * n, page_number=1, source="a") for n in (1, 2, 3, 4, 5)]
    assert embedder.embed_chunks(chunks) == [[float(n), 1.0] for n in (1, 2, 3, 4, 5)]
    assert [len(texts) for texts, _ in embedder._client.calls] == [2, 2, 1]
    assert {model for _, model in embedder._client.calls} == {"BAAI/bge-small-en-v1.5"}
    assert embedder.embed_texts([]) == []


def test_queries_get_the_prefix_and_documents_do_not():
    embedder = make_embedder(query_prefix="Represent: ")
    embedder.embed_texts(["doc"])
    embedder.embed_query("q")
    assert [texts for texts, _ in embedder._client.calls] == [["doc"], ["Represent: q"]]


def test_rate_limits_and_server_errors_are_retried():
    embedder = make_embedder(failures=[FakeHTTPError(429), FakeHTTPError(503)])
    assert embedder.embed_texts(["abc"]) == [[3.0, 1.0]]
    assert len(embedder._client.calls) == 3


def test_client_errors_are_not_retried():
    embedder = make_embedder(failures=[FakeHTTPError(401)])
    with pytest.raises(FakeHTTPError):
        embedder.embed_texts(["abc"])
    assert len(embedder._client.calls) == 1


def test_retries_give_up_after_the_limit():
    embedder = make_embedder(failures=[FakeHTTPError(503)] * 10)
    with pytest.raises(FakeHTTPError):
        embedder.embed_texts(["abc"])
    assert len(embedder._client.calls) == embedder.max_retries + 1


def test_unexpected_output_shape_is_an_error():
    embedder = make_embedder()
    embedder._client.feature_extraction = lambda texts, model: np.zeros((1, 2, 3))
    with pytest.raises(ValueError, match="Unexpected embedding shape"):
        embedder.embed_texts(["a"])


def test_embedder_passes_the_token_to_the_hf_client():
    assert Embedder(token="hf_secret")._client.token == "hf_secret"
    assert Embedder(token="")._client.token is None


class BrokenEmbedder(FakeEmbedder):
    def embed_texts(self, texts):
        raise RuntimeError("HF API down")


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
    result = make_pipeline(tmp_path, BrokenEmbedder()).ingest_pdf(TRANSFORMER_PDF, filename="p.pdf")
    assert result.status == "failed"
    assert "HF API down" in result.error_message


def test_ingest_multiple_accepts_paths_and_bytes(tmp_path):
    path = tmp_path / "disk.pdf"
    path.write_bytes(TRANSFORMER_PDF)
    results = make_pipeline(tmp_path).ingest_multiple_pdfs([path, (transformer_pdf("mem"), "mem.pdf")])
    assert [(r.source, r.status) for r in results] == [("disk.pdf", "success"), ("mem.pdf", "success")]


def test_a_failed_reupload_keeps_the_old_version(tmp_path):
    pipeline = make_pipeline(tmp_path)
    assert pipeline.ingest_pdf(TRANSFORMER_PDF, filename="paper.pdf").status == "success"
    before = pipeline.vector_store.get_stats()["total_chunks"]

    pipeline.embedder = BrokenEmbedder()
    result = pipeline.ingest_pdf(transformer_pdf("v2"), filename="paper.pdf", overwrite=True)
    assert result.status == "failed"
    assert pipeline.vector_store.get_stats()["total_chunks"] == before


def test_content_hash_lookup(tmp_path):
    pipeline = make_pipeline(tmp_path)
    pipeline.ingest_pdf(TRANSFORMER_PDF, filename="paper.pdf")
    store = pipeline.vector_store
    assert store.has_source("paper.pdf") and not store.has_source("other.pdf")
    assert store.find_by_hash(hashlib.sha256(TRANSFORMER_PDF).hexdigest()) == "paper.pdf"
    assert store.find_by_hash("0" * 64) is None
