"""API behaviour: workspaces, upload limits, file names, error codes, concurrency."""

import threading
import time

import httpx
import pytest
import respx

import app as app_module
from conftest import (
    SESSION,
    TRANSFORMER_PDF,
    WS_A,
    WS_B,
    FakeEmbedder,
    chat_body,
    transformer_pdf,
    upload,
    ws,
)
from src.config import DEFAULT_CHAT_MODEL
from src.llm_client import OPENROUTER_API_URL

OK_ANSWER = httpx.Response(200, json={"choices": [{"message": {"content": "Self attention."}}]})


def test_health_reports_the_default_free_model(client):
    assert client.get("/api/health").json() == {"status": "healthy", "model": DEFAULT_CHAT_MODEL}
    assert "rerank" not in DEFAULT_CHAT_MODEL


def test_frontend_is_served(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "<html" in page.text.lower()


# --- workspaces ------------------------------------------------------------


@pytest.mark.parametrize("header", [None, "short", "../../etc/passwd-xxxxxxxx", "a" * 65])
def test_document_routes_require_a_valid_workspace(client, header):
    headers = ws(header) if header else {}
    assert client.get("/api/documents", headers=headers).status_code == 400
    assert client.delete("/api/documents", headers=headers).status_code == 400


def test_workspaces_cannot_see_or_delete_each_others_documents(client):
    assert upload(client, WS_A, [("paper.pdf", TRANSFORMER_PDF)]).json()[0]["status"] == "success"

    assert client.get("/api/documents", headers=ws(WS_B)).json()["total_documents"] == 0
    assert client.delete("/api/documents/paper.pdf", headers=ws(WS_B)).status_code == 404
    assert client.delete("/api/documents", headers=ws(WS_B)).status_code == 200

    docs_a = client.get("/api/documents", headers=ws(WS_A)).json()
    assert docs_a["documents"] == {"paper.pdf": docs_a["total_chunks"]}
    assert docs_a["total_chunks"] > 0


def test_delete_one_and_clear_all_in_own_workspace(client):
    upload(client, WS_A, [("a.pdf", transformer_pdf("a")), ("b.pdf", transformer_pdf("b"))])
    assert client.delete("/api/documents/a.pdf", headers=ws(WS_A)).status_code == 200
    assert list(client.get("/api/documents", headers=ws(WS_A)).json()["documents"]) == ["b.pdf"]
    assert client.delete("/api/documents", headers=ws(WS_A)).status_code == 200
    assert client.get("/api/documents", headers=ws(WS_A)).json()["total_documents"] == 0


def test_overwrite_reindexes_an_existing_document(client):
    upload(client, WS_A, [("paper.pdf", TRANSFORMER_PDF)])
    again = client.post(
        "/api/upload",
        headers=ws(WS_A),
        files=[("files", ("paper.pdf", TRANSFORMER_PDF, "application/pdf"))],
        data={"overwrite": "true"},
    ).json()[0]
    assert again["status"] == "success"
    docs = client.get("/api/documents", headers=ws(WS_A)).json()
    assert docs["total_chunks"] == again["chunks_count"]  # replaced, not duplicated


# --- file names --------------------------------------------------------------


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


# --- upload limits -------------------------------------------------------------


def test_upload_rejects_files_that_are_too_large(make_client):
    client = make_client(max_upload_mb=1 / 1024)  # 1 KB
    response = upload(client, WS_A, [("big.pdf", b"%PDF-" + b"0" * 2048)])
    assert response.status_code == 413
    assert "larger than" in response.json()["detail"]


def test_upload_rejects_files_that_are_not_pdfs(client):
    assert upload(client, WS_A, [("notes.txt", b"hello")]).status_code == 415
    renamed = upload(client, WS_A, [("fake.pdf", b"just text renamed to pdf")])
    assert renamed.status_code == 415
    assert "%PDF" in renamed.json()["detail"]


def test_upload_reports_pdfs_with_too_many_pages(make_client):
    client = make_client(max_pdf_pages=1)
    result = upload(client, WS_A, [("long.pdf", TRANSFORMER_PDF)]).json()[0]
    assert result["status"] == "failed"
    assert "limit is 1" in result["error_message"]


def test_upload_reports_corrupt_pdfs(client):
    result = upload(client, WS_A, [("broken.pdf", b"%PDF-1.7 but nothing else")]).json()[0]
    assert result["status"] == "failed"
    assert result["error_message"]


def test_workspace_document_limit(make_client):
    client = make_client(max_docs_per_workspace=2)
    assert (
        upload(client, WS_A, [("a.pdf", transformer_pdf("a")), ("b.pdf", transformer_pdf("b"))]).status_code
        == 200
    )
    assert upload(client, WS_A, [("c.pdf", transformer_pdf("c"))]).status_code == 409
    # Re-uploading an existing name does not count as a new document.
    assert upload(client, WS_A, [("a.pdf", transformer_pdf("a"))]).json()[0]["status"] == "skipped"
    # Too many files in one request is rejected before indexing anything.
    three = [(f"{i}.pdf", transformer_pdf(str(i))) for i in range(3)]
    assert upload(client, WS_B, three).status_code == 400


# --- chat and error codes -----------------------------------------------------------


def test_chat_without_any_api_key_returns_400(client):
    response = client.post("/api/chat", json=chat_body())
    assert response.status_code == 400
    assert "No OpenRouter API key" in response.json()["detail"]


@respx.mock
def test_invalid_api_key_returns_401(client):
    respx.post(OPENROUTER_API_URL).mock(return_value=httpx.Response(401, json={"error": {"message": "bad"}}))
    assert client.post("/api/chat", json=chat_body(api_key="sk-or-wrong")).status_code == 401


@respx.mock
def test_all_models_failing_returns_502(client):
    respx.post(OPENROUTER_API_URL).mock(
        return_value=httpx.Response(200, json={"error": {"message": "provider overloaded"}})
    )
    assert client.post("/api/chat", json=chat_body(api_key="sk-or-test")).status_code == 502


@respx.mock
def test_chat_answers_from_the_callers_workspace_only(client):
    route = respx.post(OPENROUTER_API_URL).mock(return_value=OK_ANSWER)
    upload(client, WS_A, [("paper.pdf", TRANSFORMER_PDF)])

    # Threshold 0: this test is about which documents are searched, not scores.
    mine = client.post("/api/chat", json=chat_body(api_key="sk-or-test", similarity_threshold=0)).json()
    assert mine["answer"] == "Self attention."
    assert mine["model_used"] == DEFAULT_CHAT_MODEL
    assert {s["source"] for s in mine["sources"]} == {"paper.pdf"}

    other = client.post(
        "/api/chat",
        json=chat_body(
            api_key="sk-or-test", workspace_id=WS_B, session_id="sess_otherotherother", similarity_threshold=0
        ),
    ).json()
    assert other["sources"] == []
    assert route.call_count == 2


@respx.mock
def test_filter_source_restricts_retrieval_to_one_document(client):
    respx.post(OPENROUTER_API_URL).mock(return_value=OK_ANSWER)
    upload(client, WS_A, [("a.pdf", transformer_pdf("a")), ("b.pdf", transformer_pdf("b"))])
    answer = client.post(
        "/api/chat", json=chat_body(api_key="sk-or-test", filter_source="b.pdf", similarity_threshold=0)
    ).json()
    assert {s["source"] for s in answer["sources"]} == {"b.pdf"}


@respx.mock
def test_server_key_cannot_be_used_for_paid_models(make_client):
    client = make_client(openrouter_api_key="sk-or-server")
    route = respx.post(OPENROUTER_API_URL).mock(return_value=OK_ANSWER)

    client.post("/api/chat", json=chat_body(model="anthropic/claude-expensive"))
    assert DEFAULT_CHAT_MODEL.encode() in route.calls.last.request.read()
    assert route.calls.last.request.headers["Authorization"] == "Bearer sk-or-server"

    # With the user's own key, their chosen model is used.
    client.post("/api/chat", json=chat_body(model="anthropic/claude-expensive", api_key="sk-or-user"))
    assert b"anthropic/claude-expensive" in route.calls.last.request.read()


@respx.mock
def test_session_history_is_sent_and_can_be_reset(client):
    route = respx.post(OPENROUTER_API_URL).mock(return_value=OK_ANSWER)
    client.post("/api/chat", json=chat_body(api_key="k", query="First question"))
    client.post("/api/chat", json=chat_body(api_key="k", query="Second question"))
    assert b"First question" in route.calls.last.request.read()

    assert client.post(f"/api/session/{SESSION}/reset").status_code == 200
    client.post("/api/chat", json=chat_body(api_key="k", query="Third question"))
    assert b"First question" not in route.calls.last.request.read()


def test_request_validation(client):
    assert client.post("/api/chat", json=chat_body(session_id="default")).status_code == 422
    assert client.post("/api/chat", json=chat_body(top_k=500)).status_code == 422
    assert client.post("/api/chat", json=chat_body(query="x" * 5000)).status_code == 422
    assert client.post("/api/chat", json=chat_body(query="   ")).status_code == 400
    assert client.post("/api/chat", json=chat_body(workspace_id="nope")).status_code == 400
    assert client.post("/api/session/bad id!/reset").status_code in (404, 422)


# --- concurrency and CORS ------------------------------------------------------------


@respx.mock
def test_slow_embedding_does_not_block_other_requests(make_client):
    respx.post(OPENROUTER_API_URL).mock(return_value=OK_ANSWER)
    client = make_client(embedder=FakeEmbedder(query_delay=1.5))

    worker = threading.Thread(target=lambda: client.post("/api/chat", json=chat_body(api_key="sk-or-test")))
    worker.start()
    time.sleep(0.3)  # the chat request is now inside the slow embedding call

    started = time.perf_counter()
    assert client.get("/api/health").status_code == 200
    waited = time.perf_counter() - started
    worker.join()
    assert waited < 0.5, f"health check waited {waited:.2f}s behind the chat request"


def test_no_cross_origin_access(client):
    response = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def test_same_file_under_another_name_is_skipped(client):
    assert upload(client, WS_A, [("paper.pdf", TRANSFORMER_PDF)]).json()[0]["status"] == "success"
    [result] = upload(client, WS_A, [("copy.pdf", TRANSFORMER_PDF)]).json()
    assert result["status"] == "skipped"
    assert "same content as 'paper.pdf'" in result["error_message"]
    assert list(client.get("/api/documents", headers=ws(WS_A)).json()["documents"]) == ["paper.pdf"]
    # Another workspace may hold its own copy.
    assert upload(client, WS_B, [("copy.pdf", TRANSFORMER_PDF)]).json()[0]["status"] == "success"
