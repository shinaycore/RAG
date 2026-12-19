import asyncio
import os
import re
import unicodedata
from contextlib import asynccontextmanager
from typing import Annotated, Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, Path, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config.logger import get_logger
from src.chat_engine import ChatEngine
from src.errors import DocumentLimitError, RAGError
from src.pipeline import IngestionPipeline, IngestionResult
from src.vector_store import VectorStore, WorkspaceStores, is_valid_workspace_id

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Limits (overridable through environment variables)
# ---------------------------------------------------------------------------
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "200"))
MAX_DOCS_PER_WORKSPACE = int(os.getenv("MAX_DOCS_PER_WORKSPACE", "5"))
WORKSPACE_TTL_HOURS = float(os.getenv("WORKSPACE_TTL_HOURS", "24"))
CHROMA_PATH = "data/chroma_db"

PDF_MAGIC = b"%PDF-"
SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"
MAX_FILENAME_CHARS = 120

# ---------------------------------------------------------------------------
# Shared application-wide singletons (initialized once at startup)
# ---------------------------------------------------------------------------
_pipeline: IngestionPipeline | None = None
_chat_engine: ChatEngine | None = None
_workspaces: WorkspaceStores | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize heavy singletons once at startup, release at shutdown."""
    global _pipeline, _chat_engine, _workspaces
    log.info("Starting up: loading embedder, vector store, and chat engine...")
    _workspaces = WorkspaceStores(
        persist_directory=CHROMA_PATH,
        ttl_seconds=WORKSPACE_TTL_HOURS * 3600,
    )
    default_store = VectorStore(persist_directory=CHROMA_PATH, client=_workspaces.client)
    _pipeline = IngestionPipeline(vector_store=default_store, max_pages=MAX_PDF_PAGES)
    _chat_engine = ChatEngine(
        embedder=_pipeline.embedder,
        vector_store=default_store,
    )
    log.info("Application ready.")
    yield
    log.info("Shutting down.")


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
# No CORS middleware: the frontend is served from this same origin, so other
# websites have no reason to call this API from a browser.
app = FastAPI(
    title="Multi-PDF Conversational RAG API",
    description=(
        "Upload multiple PDFs, index them into ChromaDB, and chat with them "
        "using OpenRouter free LLMs with BYOK (Bring Your Own Key) support. "
        "Documents belong to a workspace, sent in the `X-Workspace-ID` header."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


@app.exception_handler(RAGError)
async def rag_error_handler(request: Request, exc: RAGError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(pattern=SESSION_ID_PATTERN)
    workspace_id: str
    api_key: Optional[str] = None
    model: Optional[str] = Field(default=None, max_length=200)
    top_k: int = Field(default=6, ge=1, le=20)
    similarity_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    filter_source: Optional[str] = None


class CitationSourceSchema(BaseModel):
    source: str
    page_number: int
    score: Optional[float]
    text_preview: str


class ChatResponseSchema(BaseModel):
    answer: str
    sources: list[CitationSourceSchema]
    session_id: str
    model_used: str


class IngestionResultSchema(BaseModel):
    source: str
    pages_count: int
    chunks_count: int
    status: str
    error_message: Optional[str]
    duration_seconds: float


class DocumentStatsSchema(BaseModel):
    collection_name: str
    total_chunks: int
    total_documents: int
    documents: dict[str, int]


class MessageSchema(BaseModel):
    message: str


# ---------------------------------------------------------------------------
# Dependency helpers
# ---------------------------------------------------------------------------
def get_pipeline() -> IngestionPipeline:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized.")
    return _pipeline


def get_chat_engine() -> ChatEngine:
    if _chat_engine is None:
        raise HTTPException(status_code=503, detail="Chat engine not initialized.")
    return _chat_engine


def get_workspace_store(workspace_id: str | None) -> VectorStore:
    """Returns the caller's own document collection."""
    if _workspaces is None:
        raise HTTPException(status_code=503, detail="Vector store not initialized.")
    if not workspace_id or not is_valid_workspace_id(workspace_id):
        raise HTTPException(
            status_code=400,
            detail="Missing or invalid workspace id (16-64 letters, digits or dashes).",
        )
    _workspaces.sweep()
    return _workspaces.get(workspace_id)


WorkspaceHeader = Annotated[str | None, Header(alias="X-Workspace-ID")]


def safe_filename(name: str | None) -> str:
    """
    Reduces an uploaded file name to a short, printable base name. The name is
    shown in the UI and stored as metadata, so path parts and control
    characters are removed.
    """
    base = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    base = "".join(ch for ch in base if unicodedata.category(ch)[0] != "C")
    base = re.sub(r"\s+", " ", base).strip()
    stem, dot, ext = base.rpartition(".")
    if not dot:
        stem, ext = base, ""
    stem = stem[: MAX_FILENAME_CHARS - 4].strip() or "document"
    return f"{stem}.{ext.lower()}" if ext else stem


async def read_limited(upload: UploadFile, limit: int) -> bytes:
    """Reads at most `limit` bytes; anything larger is rejected with 413."""
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"'{safe_filename(upload.filename)}' is larger than {MAX_UPLOAD_MB:g} MB.",
        )
    return data


# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------
@app.get("/api/health", tags=["System"])
async def health_check():
    """Cheap liveness check: it does not touch the vector store."""
    engine = get_chat_engine()
    return {"status": "healthy", "model": engine.llm_client.default_model}


# ---------------------------------------------------------------------------
# Upload & Ingest PDFs
# ---------------------------------------------------------------------------
@app.post(
    "/api/upload",
    response_model=list[IngestionResultSchema],
    tags=["Documents"],
    summary="Upload and index one or more PDF files",
)
async def upload_pdfs(
    files: list[UploadFile] = File(...),
    overwrite: bool = Form(False),
    workspace_id: WorkspaceHeader = None,
):
    """
    Upload one or more PDF files into your workspace. Each file is extracted,
    chunked, embedded, and stored in ChromaDB.

    - **overwrite**: If `true`, re-indexes the document even if it already exists.
    """
    pipeline = get_pipeline()
    store = get_workspace_store(workspace_id)

    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    if len(files) > MAX_DOCS_PER_WORKSPACE:
        raise HTTPException(
            status_code=400,
            detail=f"Upload at most {MAX_DOCS_PER_WORKSPACE} files at a time.",
        )

    # Validate every file before indexing any of them.
    uploads: list[tuple[str, bytes]] = []
    for f in files:
        name = safe_filename(f.filename)
        if not name.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=415,
                detail=f"'{name}' is not a PDF file. Only PDF uploads are supported.",
            )
        data = await read_limited(f, MAX_UPLOAD_BYTES)
        if not data.startswith(PDF_MAGIC):
            raise HTTPException(
                status_code=415,
                detail=f"'{name}' does not look like a PDF (missing %PDF header).",
            )
        uploads.append((name, data))

    indexed = set(await asyncio.to_thread(store.get_indexed_sources))
    new_names = {name for name, _ in uploads} - indexed
    if len(indexed) + len(new_names) > MAX_DOCS_PER_WORKSPACE:
        raise DocumentLimitError(
            f"A workspace holds at most {MAX_DOCS_PER_WORKSPACE} documents "
            f"({len(indexed)} already indexed). Remove some first."
        )

    results: list[IngestionResult] = []
    for name, data in uploads:
        result = await asyncio.to_thread(
            pipeline.ingest_pdf, data, filename=name, overwrite=overwrite, vector_store=store
        )
        results.append(result)
        log.info(
            f"Upload result — {result.source}: {result.status} "
            f"({result.chunks_count} chunks in {result.duration_seconds}s)"
        )

    return [
        IngestionResultSchema(
            source=r.source,
            pages_count=r.pages_count,
            chunks_count=r.chunks_count,
            status=r.status,
            error_message=r.error_message,
            duration_seconds=r.duration_seconds,
        )
        for r in results
    ]


# ---------------------------------------------------------------------------
# Conversational Chat
# ---------------------------------------------------------------------------
@app.post(
    "/api/chat",
    response_model=ChatResponseSchema,
    tags=["Chat"],
    summary="Ask a question across the PDFs in your workspace",
)
async def chat(request: ChatRequest):
    """
    Send a question and receive a grounded answer with citations.

    - **api_key**: Your OpenRouter API key (BYOK). If omitted, falls back to the server `.env` key.
    - **session_id**: A unique string to track multi-turn conversation history.
    - **workspace_id**: The workspace whose documents are searched.
    - **filter_source**: Optional PDF filename to restrict retrieval to a single document.
    """
    engine = get_chat_engine()
    store = get_workspace_store(request.workspace_id)

    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    # MissingAPIKeyError, InvalidAPIKeyError and LLMUnavailableError are turned
    # into 400 / 401 / 502 responses by rag_error_handler.
    response = await engine.query(
        user_query=request.query,
        session_id=request.session_id,
        api_key=request.api_key or None,
        model=request.model or None,
        top_k=request.top_k,
        similarity_threshold=request.similarity_threshold,
        filter_source=request.filter_source,
        vector_store=store,
    )

    return ChatResponseSchema(
        answer=response.answer,
        sources=[
            CitationSourceSchema(
                source=s.source,
                page_number=s.page_number,
                score=s.score,
                text_preview=s.text_preview,
            )
            for s in response.sources
        ],
        session_id=response.session_id,
        model_used=response.model_used,
    )


# ---------------------------------------------------------------------------
# Document Management
# ---------------------------------------------------------------------------
@app.get(
    "/api/documents",
    response_model=DocumentStatsSchema,
    tags=["Documents"],
    summary="List the documents in your workspace",
)
async def get_documents(workspace_id: WorkspaceHeader = None):
    """Returns the PDF names in your workspace and their chunk counts."""
    store = get_workspace_store(workspace_id)
    stats = await asyncio.to_thread(store.get_stats)
    return DocumentStatsSchema(**stats)


@app.delete(
    "/api/documents/{filename}",
    response_model=MessageSchema,
    tags=["Documents"],
    summary="Delete a PDF from your workspace",
)
async def delete_document(filename: str, workspace_id: WorkspaceHeader = None):
    """
    Removes all indexed chunks for the specified PDF from your workspace.
    The filename must match exactly as stored (e.g., `BERT.pdf`).
    """
    store = get_workspace_store(workspace_id)
    deleted_count = await asyncio.to_thread(store.delete_source, filename)
    if deleted_count == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No document named '{filename}' found in your workspace.",
        )
    return MessageSchema(message=f"Deleted {deleted_count} chunks for '{filename}'.")


@app.delete(
    "/api/documents",
    response_model=MessageSchema,
    tags=["Documents"],
    summary="Clear all documents in your workspace",
)
async def clear_all_documents(workspace_id: WorkspaceHeader = None):
    """Permanently deletes all documents in your workspace (no one else's)."""
    store = get_workspace_store(workspace_id)
    await asyncio.to_thread(store.clear)
    return MessageSchema(message="All documents in your workspace have been cleared.")


# ---------------------------------------------------------------------------
# Session Management
# ---------------------------------------------------------------------------
@app.post(
    "/api/session/{session_id}/reset",
    response_model=MessageSchema,
    tags=["Chat"],
    summary="Reset conversation memory for a session",
)
async def reset_session(session_id: Annotated[str, Path(pattern=SESSION_ID_PATTERN)]):
    """Clears the multi-turn conversation history for the given session ID."""
    engine = get_chat_engine()
    engine.session_manager.clear_session(session_id)
    return MessageSchema(message=f"Session '{session_id}' memory has been cleared.")


# ---------------------------------------------------------------------------
# Static File Serving (Frontend)
# ---------------------------------------------------------------------------
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        return FileResponse(os.path.join(static_dir, "index.html"))
