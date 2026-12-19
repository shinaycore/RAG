"""
API tests for the Phase 1 fixes (see IMPROVING_STEPS.md).

Embeddings and OpenRouter are faked, so these run offline and cost nothing:
    pytest test/test_api_phase1.py
"""

import hashlib
import re
import threading
import time

import httpx
import pymupdf
import pytest
import respx
from fastapi.testclient import TestClient

import app as app_module
from src.embedding import Embedder
from src.llm_client import DEFAULT_MODEL, OPENROUTER_API_URL

WS_A = "aaaaaaaa-1111-2222-3333-444444444444"
WS_B = "bbbbbbbb-1111-2222-3333-444444444444"
SESSION = "sess_0123456789abcdef"


def fake_vector(text: str, dim: int = 64) -> list[float]:
    """Deterministic bag-of-words vector, so similar texts score higher."""
    vec = [0.0] * dim
    for word in re.findall(r"\w+", text.lower()):
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    norm = sum(v * v for v in vec) ** 0.5 or 1.0
    return [v / norm for v in vec]


def make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_text((50, 72), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


TRANSFORMER_PDF = make_pdf(
    [
        "The Transformer relies entirely on self attention to compute representations "
        "of its input and output without recurrence or convolution layers at all.",
        "Multi head attention lets the model attend to information from different "
        "representation subspaces at different positions in the sequence.",
    ]
)


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Ignore any local .env: no server key, default model, a fresh database.
    monkeypatch.setattr(app_module.settings, "openrouter_api_key", "")
    monkeypatch.setattr(app_module.settings, "openrouter_model", DEFAULT_MODEL)
    monkeypatch.setattr(app_module.settings, "chroma_db_path", str(tmp_path / "chroma"))
    monkeypatch.setattr(Embedder, "embed_texts", lambda self, texts: [fake_vector(t) for t in texts])
    monkeypatch.setattr(Embedder, "embed_query", lambda self, q: fake_vector(q))
    with TestClient(app_module.app) as c:
        yield c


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


# --- 1.1 default model -------------------------------------------------------


def test_default_model_is_a_free_chat_model(client):
    assert DEFAULT_MODEL == "google/gemma-4-31b-it:free"
    assert "rerank" not in DEFAULT_MODEL
    assert client.get("/api/health").json()["model"] == DEFAULT_MODEL


# --- 1.2 workspace isolation ---------------------------------------------------


def test_document_routes_require_a_valid_workspace(client):
    assert client.get("/api/documents").status_code == 400
    assert client.get("/api/documents", headers=ws("short")).status_code == 400
    assert client.get("/api/documents", headers=ws("../../etc/passwd-xxxxxxxx")).status_code == 400
    assert client.delete("/api/documents").status_code == 400


def test_workspaces_cannot_see_or_delete_each_others_documents(client):
    assert upload(client, WS_A, [("paper.pdf", TRANSFORMER_PDF)]).json()[0]["status"] == "success"

    assert client.get("/api/documents", headers=ws(WS_B)).json()["total_documents"] == 0
    assert client.delete("/api/documents/paper.pdf", headers=ws(WS_B)).status_code == 404
    assert client.delete("/api/documents", headers=ws(WS_B)).status_code == 200

    docs_a = client.get("/api/documents", headers=ws(WS_A)).json()
    assert docs_a["documents"] == {"paper.pdf": docs_a["total_chunks"]}
    assert docs_a["total_chunks"] > 0


def test_idle_workspaces_are_deleted(tmp_path):
    from src.vector_store import WorkspaceStores

    now = [1000.0]
    stores = WorkspaceStores(str(tmp_path / "chroma"), ttl_seconds=60, clock=lambda: now[0])
    stores.get(WS_A)._collection.add(ids=["x"], embeddings=[[0.1, 0.2]], documents=["x"])
    now[0] += 30
    stores.get(WS_B)._collection.add(ids=["y"], embeddings=[[0.1, 0.2]], documents=["y"])
    now[0] += 40  # A idle 70 s, B idle 40 s
    assert stores.sweep() == 1
    assert stores.get(WS_A)._collection.count() == 0  # recreated empty
    assert stores.get(WS_B)._collection.count() == 1


# --- 1.3 file names ------------------------------------------------------------


def test_uploaded_file_names_are_reduced_to_a_safe_base_name(client):
    results = upload(client, WS_A, [("..\\..\\secret/../report.PDF", TRANSFORMER_PDF)]).json()
    assert results[0]["source"] == "report.pdf"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("re\x00port\n.pdf", "report.pdf"),
        ("C:\\Users\\me\\cv.pdf", "cv.pdf"),
        ("   spaced    out  .pdf", "spaced out.pdf"),
        ("x" * 500 + ".pdf", "x" * 116 + ".pdf"),
        (".pdf", "document.pdf"),
        (None, "document"),
    ],
)
def test_safe_filename(raw, expected):
    assert app_module.safe_filename(raw) == expected


def test_html_in_file_names_is_stored_as_plain_data(client):
    name = "<img src=x onerror=alert(1)>.pdf"
    assert upload(client, WS_A, [(name, TRANSFORMER_PDF)]).json()[0]["status"] == "success"
    # The API returns the name as data; static/app.js renders it with textContent.
    assert name in client.get("/api/documents", headers=ws(WS_A)).json()["documents"]


# --- 1.4 upload limits -----------------------------------------------------------


def test_upload_rejects_files_that_are_too_large(client, monkeypatch):
    monkeypatch.setattr(app_module.settings, "max_upload_mb", 1 / 1024)  # 1 KB
    response = upload(client, WS_A, [("big.pdf", b"%PDF-" + b"0" * 2048)])
    assert response.status_code == 413
    assert "larger than" in response.json()["detail"]


def test_upload_rejects_files_that_are_not_pdfs(client):
    assert upload(client, WS_A, [("notes.txt", b"hello")]).status_code == 415
    renamed = upload(client, WS_A, [("fake.pdf", b"just text renamed to pdf")])
    assert renamed.status_code == 415
    assert "%PDF" in renamed.json()["detail"]


def test_upload_rejects_pdfs_with_too_many_pages(client, monkeypatch):
    monkeypatch.setattr(app_module.get_pipeline(), "max_pages", 1)
    result = upload(client, WS_A, [("long.pdf", TRANSFORMER_PDF)]).json()[0]
    assert result["status"] == "failed"
    assert "limit is 1" in result["error_message"]


def test_workspace_document_limit(client, monkeypatch):
    monkeypatch.setattr(app_module.settings, "max_docs_per_workspace", 2)
    assert upload(client, WS_A, [("a.pdf", TRANSFORMER_PDF), ("b.pdf", TRANSFORMER_PDF)]).status_code == 200
    response = upload(client, WS_A, [("c.pdf", TRANSFORMER_PDF)])
    assert response.status_code == 409
    # Re-uploading an existing name does not count as a new document.
    assert upload(client, WS_A, [("a.pdf", TRANSFORMER_PDF)]).json()[0]["status"] == "skipped"


# --- 1.5 error codes ----------------------------------------------------------------


def test_chat_without_any_api_key_returns_400(client):
    response = client.post("/api/chat", json=chat_body())
    assert response.status_code == 400
    assert "No OpenRouter API key" in response.json()["detail"]


@respx.mock
def test_invalid_api_key_returns_401(client):
    respx.post(OPENROUTER_API_URL).mock(return_value=httpx.Response(401, json={"error": {"message": "bad"}}))
    response = client.post("/api/chat", json=chat_body(api_key="sk-or-wrong"))
    assert response.status_code == 401


@respx.mock
def test_all_models_failing_returns_502(client):
    respx.post(OPENROUTER_API_URL).mock(
        return_value=httpx.Response(200, json={"error": {"message": "provider overloaded"}})
    )
    response = client.post("/api/chat", json=chat_body(api_key="sk-or-test"))
    assert response.status_code == 502


@respx.mock
def test_chat_answers_from_the_callers_workspace_only(client):
    route = respx.post(OPENROUTER_API_URL).mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": "Self attention."}}]})
    )
    upload(client, WS_A, [("paper.pdf", TRANSFORMER_PDF)])

    mine = client.post("/api/chat", json=chat_body(api_key="sk-or-test")).json()
    assert mine["answer"] == "Self attention."
    assert {s["source"] for s in mine["sources"]} == {"paper.pdf"}

    other = client.post(
        "/api/chat", json=chat_body(api_key="sk-or-test", workspace_id=WS_B, session_id="sess_otherotherother")
    ).json()
    assert other["sources"] == []
    assert route.call_count == 2


@respx.mock
def test_server_key_cannot_be_used_for_paid_models(client, monkeypatch):
    route = respx.post(OPENROUTER_API_URL).mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
    )
    monkeypatch.setattr(app_module.get_chat_engine().llm_client, "default_api_key", "sk-or-server")

    client.post("/api/chat", json=chat_body(model="anthropic/claude-expensive"))
    assert route.calls.last.request.read().decode().count(DEFAULT_MODEL) == 1

    # With the user's own key, their chosen model is used.
    client.post("/api/chat", json=chat_body(model="anthropic/claude-expensive", api_key="sk-or-user"))
    assert b"anthropic/claude-expensive" in route.calls.last.request.read()


def test_request_validation(client):
    assert client.post("/api/chat", json=chat_body(session_id="default")).status_code == 422
    assert client.post("/api/chat", json=chat_body(top_k=500)).status_code == 422
    assert client.post("/api/chat", json=chat_body(query="x" * 5000)).status_code == 422
    assert client.post("/api/session/bad id!/reset").status_code in (404, 422)
    assert client.post(f"/api/session/{SESSION}/reset").status_code == 200


# --- 1.6 event loop -----------------------------------------------------------------


@respx.mock
def test_slow_embedding_does_not_block_other_requests(client, monkeypatch):
    respx.post(OPENROUTER_API_URL).mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
    )

    def slow_embed(self, q):
        time.sleep(1.5)
        return fake_vector(q)

    monkeypatch.setattr(Embedder, "embed_query", slow_embed)
    worker = threading.Thread(target=lambda: client.post("/api/chat", json=chat_body(api_key="sk-or-test")))
    worker.start()
    time.sleep(0.3)  # the chat request is now inside the slow embedding call

    started = time.perf_counter()
    assert client.get("/api/health").status_code == 200
    waited = time.perf_counter() - started
    worker.join()
    assert waited < 0.5, f"health check waited {waited:.2f}s behind the chat request"


# --- 1.7 CORS -------------------------------------------------------------------------


def test_no_cross_origin_access(client):
    response = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers
