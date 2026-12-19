"""
FastAPI app: routes, upload limits, workspaces and error handling.

`create_app()` builds the app from a `Settings` object and optional
components, so tests can run it with fakes. `uvicorn app:app` uses the
module-level `app`, built from the environment / `.env`.
"""

import asyncio
import os
import re
import unicodedata
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, File, Form, Header, HTTPException, Path, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config.logger import get_logger
from src.chat_engine import ChatEngine
from src.chunker import TextChunker
from src.config import Settings, get_settings
from src.embedding import Embedder
from src.errors import DocumentLimitError, RAGError
from src.llm_client import LLMClient
from src.pipeline import IngestionPipeline
from src.vector_store import VectorStore, WorkspaceStores, is_valid_workspace_id

log = get_logger(__name__)

PDF_MAGIC = b"%PDF-"
SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"
MAX_FILENAME_CHARS = 120
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


# ---------------------------------------------------------------------------
# Services built once at startup
# ---------------------------------------------------------------------------
@dataclass
class Services:
    settings: Settings
    pipeline: IngestionPipeline
    chat_engine: ChatEngine
    workspaces: WorkspaceStores


def build_services(
    settings: Settings,
    embedder: Embedder | None = None,
    llm_client: LLMClient | None = None,
) -> Services:
    workspaces = WorkspaceStores(
        persist_directory=settings.chroma_db_path,
        ttl_seconds=settings.workspace_ttl_hours * 3600,
    )
    # Store outside any workspace; the API always passes a workspace store.
    default_store = VectorStore(persist_directory=settings.chroma_db_path, client=workspaces.client)
    embedder = embedder or Embedder(
        model_name=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
        token=settings.hf_token,
        query_prefix=settings.embedding_query_prefix,
    )
    pipeline = IngestionPipeline(
        chunker=TextChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            across_pages=settings.chunk_across_pages,
        ),
        embedder=embedder,
        vector_store=default_store,
        max_pages=settings.max_pdf_pages,
    )
    llm_client = llm_client or LLMClient(
        default_api_key=settings.openrouter_api_key,
        default_model=settings.openrouter_model,
        timeout=settings.llm_timeout_seconds,
        site_url=settings.site_url,
        site_name=settings.site_name,
    )
    chat_engine = ChatEngine(embedder=embedder, vector_store=default_store, llm_client=llm_client)
    return Services(settings, pipeline, chat_engine, workspaces)


def get_services(request: Request) -> Services:
    services = getattr(request.app.state, "services", None)
    if services is None:
        raise HTTPException(status_code=503, detail="Service is starting up.")
    return services


ServicesDep = Annotated[Services, Depends(get_services)]
WorkspaceHeader = Annotated[str | None, Header(alias="X-Workspace-ID")]


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(pattern=SESSION_ID_PATTERN)
    workspace_id: str
    api_key: str | None = None
    model: str | None = Field(default=None, max_length=200)
    # When omitted, TOP_K and SIMILARITY_THRESHOLD from the settings apply.
    top_k: int | None = Field(default=None, ge=1, le=20)
    similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    filter_source: str | None = None


class CitationSourceSchema(BaseModel):
    source: str
    page_number: int
    page_end: int
    score: float | None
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
    error_message: str | None
    duration_seconds: float


class DocumentStatsSchema(BaseModel):
    collection_name: str
    total_chunks: int
    total_documents: int
    documents: dict[str, int]


class MessageSchema(BaseModel):
    message: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_workspace_store(services: Services, workspace_id: str | None) -> VectorStore:
    """Returns the caller's own document collection."""
    if not workspace_id or not is_valid_workspace_id(workspace_id):
        raise HTTPException(
            status_code=400,
            detail="Missing or invalid workspace id (16-64 letters, digits or dashes).",
        )
    services.workspaces.sweep()
    return services.workspaces.get(workspace_id)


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


async def read_limited(upload: UploadFile, limit_bytes: int, limit_mb: float) -> bytes:
    """Reads at most `limit_bytes`; anything larger is rejected with 413."""
    data = await upload.read(limit_bytes + 1)
    if len(data) > limit_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"'{safe_filename(upload.filename)}' is larger than {limit_mb:g} MB.",
        )
    return data


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
router = APIRouter(prefix="/api")


@router.get("/health", tags=["System"])
async def health_check(services: ServicesDep):
    """Cheap liveness check: it does not touch the vector store."""
    return {"status": "healthy", "model": services.chat_engine.llm_client.default_model}


@router.post(
    "/upload",
    response_model=list[IngestionResultSchema],
    tags=["Documents"],
    summary="Upload and index one or more PDF files",
)
async def upload_pdfs(
    services: ServicesDep,
    files: Annotated[list[UploadFile], File()],
    overwrite: Annotated[bool, Form()] = False,
    workspace_id: WorkspaceHeader = None,
):
    """
    Upload one or more PDF files into your workspace. Each file is extracted,
    chunked, embedded, and stored in ChromaDB.

    - **overwrite**: If `true`, re-indexes the document even if it already exists.
    """
    settings = services.settings
    store = get_workspace_store(services, workspace_id)

    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    if len(files) > settings.max_docs_per_workspace:
        raise HTTPException(
            status_code=400,
            detail=f"Upload at most {settings.max_docs_per_workspace} files at a time.",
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
        data = await read_limited(f, settings.max_upload_bytes, settings.max_upload_mb)
        if not data.startswith(PDF_MAGIC):
            raise HTTPException(
                status_code=415,
                detail=f"'{name}' does not look like a PDF (missing %PDF header).",
            )
        uploads.append((name, data))

    indexed = set(await asyncio.to_thread(store.get_indexed_sources))
    new_names = {name for name, _ in uploads} - indexed
    if len(indexed) + len(new_names) > settings.max_docs_per_workspace:
        raise DocumentLimitError(
            f"A workspace holds at most {settings.max_docs_per_workspace} documents "
            f"({len(indexed)} already indexed). Remove some first."
        )

    results = []
    for name, data in uploads:
        result = await asyncio.to_thread(
            services.pipeline.ingest_pdf, data, filename=name, overwrite=overwrite, vector_store=store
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


@router.post(
    "/chat",
    response_model=ChatResponseSchema,
    tags=["Chat"],
    summary="Ask a question across the PDFs in your workspace",
)
async def chat(request: ChatRequest, services: ServicesDep):
    """
    Send a question and receive a grounded answer with citations.

    - **api_key**: Your OpenRouter API key (BYOK). If omitted, falls back to the server key.
    - **session_id**: A unique string to track multi-turn conversation history.
    - **workspace_id**: The workspace whose documents are searched.
    - **filter_source**: Optional PDF filename to restrict retrieval to a single document.
    """
    settings = services.settings
    store = get_workspace_store(services, request.workspace_id)

    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    # MissingAPIKeyError, InvalidAPIKeyError and LLMUnavailableError become
    # 400 / 401 / 502 responses through rag_error_handler.
    response = await services.chat_engine.query(
        user_query=request.query,
        session_id=request.session_id,
        api_key=request.api_key or None,
        model=request.model or None,
        top_k=request.top_k or settings.top_k,
        similarity_threshold=(
            settings.similarity_threshold
            if request.similarity_threshold is None
            else request.similarity_threshold
        ),
        filter_source=request.filter_source,
        vector_store=store,
    )

    return ChatResponseSchema(
        answer=response.answer,
        sources=[
            CitationSourceSchema(
                source=s.source,
                page_number=s.page_number,
                page_end=s.page_end,
                score=s.score,
                text_preview=s.text_preview,
            )
            for s in response.sources
        ],
        session_id=response.session_id,
        model_used=response.model_used,
    )


@router.get(
    "/documents",
    response_model=DocumentStatsSchema,
    tags=["Documents"],
    summary="List the documents in your workspace",
)
async def get_documents(services: ServicesDep, workspace_id: WorkspaceHeader = None):
    """Returns the PDF names in your workspace and their chunk counts."""
    store = get_workspace_store(services, workspace_id)
    stats = await asyncio.to_thread(store.get_stats)
    return DocumentStatsSchema(**stats)


@router.delete(
    "/documents/{filename}",
    response_model=MessageSchema,
    tags=["Documents"],
    summary="Delete a PDF from your workspace",
)
async def delete_document(filename: str, services: ServicesDep, workspace_id: WorkspaceHeader = None):
    """
    Removes all indexed chunks for the specified PDF from your workspace.
    The filename must match exactly as stored (e.g., `BERT.pdf`).
    """
    store = get_workspace_store(services, workspace_id)
    deleted_count = await asyncio.to_thread(store.delete_source, filename)
    if deleted_count == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No document named '{filename}' found in your workspace.",
        )
    return MessageSchema(message=f"Deleted {deleted_count} chunks for '{filename}'.")


@router.delete(
    "/documents",
    response_model=MessageSchema,
    tags=["Documents"],
    summary="Clear all documents in your workspace",
)
async def clear_all_documents(services: ServicesDep, workspace_id: WorkspaceHeader = None):
    """Permanently deletes all documents in your workspace (no one else's)."""
    store = get_workspace_store(services, workspace_id)
    await asyncio.to_thread(store.clear)
    return MessageSchema(message="All documents in your workspace have been cleared.")


@router.post(
    "/session/{session_id}/reset",
    response_model=MessageSchema,
    tags=["Chat"],
    summary="Reset conversation memory for a session",
)
async def reset_session(session_id: Annotated[str, Path(pattern=SESSION_ID_PATTERN)], services: ServicesDep):
    """Clears the multi-turn conversation history for the given session ID."""
    services.chat_engine.session_manager.clear_session(session_id)
    return MessageSchema(message=f"Session '{session_id}' memory has been cleared.")


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
async def rag_error_handler(request: Request, exc: RAGError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    llm_client: LLMClient | None = None,
) -> FastAPI:
    """
    Builds the app. Heavy components are created at startup (lifespan), so
    importing this module stays cheap. Pass `embedder` / `llm_client` to
    replace the real API clients, e.g. with fakes in tests.
    """
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log.info("Starting up: loading embedder, vector store, and chat engine...")
        app.state.services = build_services(settings, embedder=embedder, llm_client=llm_client)
        log.info("Application ready.")
        yield
        log.info("Shutting down.")

    # No CORS middleware: the frontend is served from this same origin, so
    # other websites have no reason to call this API from a browser.
    app = FastAPI(
        title="Multi-PDF Conversational RAG API",
        description=(
            "Upload multiple PDFs, index them into ChromaDB, and chat with them "
            "using OpenRouter free LLMs with BYOK (Bring Your Own Key) support. "
            "Documents belong to a workspace, sent in the `X-Workspace-ID` header."
        ),
        version="1.2.0",
        lifespan=lifespan,
    )
    app.add_exception_handler(RAGError, rag_error_handler)
    app.include_router(router)

    if os.path.isdir(STATIC_DIR):
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_frontend():
            return FileResponse(os.path.join(STATIC_DIR, "index.html"))

    return app


app = create_app()
