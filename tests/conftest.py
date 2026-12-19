"""
Shared fixtures. Nothing here calls a real API: embeddings come from a
deterministic fake, and OpenRouter is mocked per test with `respx`.
"""

import contextlib
import hashlib
import re
import time

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app import create_app
from src.config import DEFAULT_CHAT_MODEL, Settings
from src.embedding import Embedder

WS_A = "aaaaaaaa-1111-2222-3333-444444444444"
WS_B = "bbbbbbbb-1111-2222-3333-444444444444"
SESSION = "sess_0123456789abcdef"


def fake_vector(text: str, dim: int = 64) -> list[float]:
    """Deterministic bag-of-words vector, so texts sharing words score higher."""
    vec = [0.0] * dim
    for word in re.findall(r"\w+", text.lower()):
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    norm = sum(v * v for v in vec) ** 0.5 or 1.0
    return [v / norm for v in vec]


class FakeEmbedder(Embedder):
    """An Embedder with no network client; optionally slow, to test concurrency."""

    def __init__(self, query_delay: float = 0.0):
        self.model_name = "fake"
        self.batch_size = 32
        self.query_prefix = ""
        self.queries_embedded: list[str] = []
        self.query_delay = query_delay
        self.texts_embedded = 0

    def embed_texts(self, texts):
        self.texts_embedded += len(texts)
        return [fake_vector(t) for t in texts]

    def embed_queries(self, queries):
        if self.query_delay:
            time.sleep(self.query_delay)
        self.queries_embedded += queries
        return [fake_vector(q) for q in queries]


def make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_text((50, 72), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


TRANSFORMER_PAGES = [
    "The Transformer relies entirely on self attention to compute representations\n"
    "of its input and output without recurrence or convolution layers at all.",
    "Multi head attention lets the model attend to information from different\n"
    "representation subspaces at different positions in the sequence.",
]


def transformer_pdf(variant: str = "") -> bytes:
    """The test paper; a different `variant` gives different file bytes (uploads are de-duplicated by content)."""
    pages = list(TRANSFORMER_PAGES)
    if variant:
        pages[-1] += f"\nCopy {variant}."
    return make_pdf(pages)


TRANSFORMER_PDF = transformer_pdf()


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Test settings: no server key, the default model, a fresh database."""
    return Settings(
        _env_file=None,
        openrouter_api_key="",
        openrouter_model=DEFAULT_CHAT_MODEL,
        hf_token="",
        chroma_db_path=str(tmp_path / "chroma"),
    )


@pytest.fixture
def make_client(settings):
    """Builds a TestClient; keyword arguments override settings, `embedder` replaces the fake."""
    with contextlib.ExitStack() as stack:

        def _make(embedder: Embedder | None = None, **overrides) -> TestClient:
            app = create_app(settings.model_copy(update=overrides), embedder=embedder or FakeEmbedder())
            return stack.enter_context(TestClient(app))

        yield _make


@pytest.fixture
def client(make_client) -> TestClient:
    return make_client()


def ws(workspace_id: str) -> dict[str, str]:
    return {"X-Workspace-ID": workspace_id}


def upload(client, workspace_id, files):
    return client.post(
        "/api/upload",
        headers=ws(workspace_id),
        files=[("files", (name, data, "application/pdf")) for name, data in files],
    )


def chat_body(**overrides):
    body = {"query": "What does the Transformer rely on?", "session_id": SESSION, "workspace_id": WS_A}
    body.update(overrides)
    return body
