import os
import asyncio
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.pipeline import IngestionPipeline, IngestionResult
from src.chat_engine import ChatEngine, SessionManager
from config.logger import get_logger

load_error = None

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Shared application-wide singletons (initialized once at startup)
# ---------------------------------------------------------------------------
_pipeline: IngestionPipeline | None = None
_chat_engine: ChatEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize heavy singletons once at startup, release at shutdown."""
    global _pipeline, _chat_engine
    log.info("Starting up: loading embedder, vector store, and chat engine...")
    _pipeline = IngestionPipeline()
    _chat_engine = ChatEngine(
        embedder=_pipeline.embedder,
        vector_store=_pipeline.vector_store,
    )
    log.info("Application ready.")
    yield
    log.info("Shutting down.")


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Multi-PDF Conversational RAG API",
    description=(
        "Upload multiple PDFs, index them into ChromaDB, and chat with them "
        "using OpenRouter free LLMs with BYOK (Bring Your Own Key) support."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    query: str
    session_id: str = "default"
    api_key: Optional[str] = None
    model: Optional[str] = None
    top_k: int = 6
    similarity_threshold: float = 0.35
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


# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------
@app.get("/api/health", tags=["System"])
async def health_check():
    """Returns service health and current default LLM model."""
    engine = get_chat_engine()
    return {
        "status": "healthy",
        "model": engine.llm_client.default_model,
        "total_chunks": get_pipeline().vector_store.get_stats()["total_chunks"],
    }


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
):
    """
    Upload one or more PDF files. Each file is extracted, chunked,
    embedded, and stored in ChromaDB.

    - **overwrite**: If `true`, re-indexes the document even if it already exists.
    """
    pipeline = get_pipeline()

    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    # Validate all uploads are PDFs
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=415,
                detail=f"'{f.filename}' is not a PDF file. Only PDF uploads are supported.",
            )

    results: list[IngestionResult] = []

    # Run ingestion in a thread pool to avoid blocking the event loop
    loop = asyncio.get_event_loop()
    for upload_file in files:
        pdf_bytes = await upload_file.read()
        result = await loop.run_in_executor(
            None,
            lambda b=pdf_bytes, name=upload_file.filename: pipeline.ingest_pdf(
                b, filename=name, overwrite=overwrite
            ),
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
    summary="Ask a question across all indexed PDFs",
)
async def chat(request: ChatRequest):
    """
    Send a question and receive a grounded answer with citations.

    - **api_key**: Your OpenRouter API key (BYOK). If omitted, falls back to the server `.env` key.
    - **session_id**: A unique string to track multi-turn conversation history.
    - **filter_source**: Optional PDF filename to restrict retrieval to a single document.
    """
    engine = get_chat_engine()

    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    try:
        response = await engine.query(
            user_query=request.query,
            session_id=request.session_id,
            api_key=request.api_key or None,
            model=request.model or None,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
            filter_source=request.filter_source,
        )
    except PermissionError as e:
        raise HTTPException(status_code=401, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))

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
    summary="List all indexed documents and chunk statistics",
)
async def get_documents():
    """Returns a list of all indexed PDF names and their chunk counts."""
    pipeline = get_pipeline()
    stats = pipeline.get_stats()
    return DocumentStatsSchema(**stats)


@app.delete(
    "/api/documents/{filename}",
    response_model=MessageSchema,
    tags=["Documents"],
    summary="Delete a specific PDF from the index",
)
async def delete_document(filename: str):
    """
    Removes all indexed chunks for the specified PDF filename from ChromaDB.
    The filename must match exactly as stored (e.g., `BERT.pdf`).
    """
    pipeline = get_pipeline()
    loop = asyncio.get_event_loop()
    deleted_count = await loop.run_in_executor(
        None, lambda: pipeline.vector_store.delete_source(filename)
    )
    if deleted_count == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No document named '{filename}' found in the index.",
        )
    return MessageSchema(message=f"Deleted {deleted_count} chunks for '{filename}'.")


@app.delete(
    "/api/documents",
    response_model=MessageSchema,
    tags=["Documents"],
    summary="Clear all indexed documents",
)
async def clear_all_documents():
    """⚠️ Permanently deletes ALL indexed documents from ChromaDB."""
    pipeline = get_pipeline()
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, pipeline.clear_all)
    return MessageSchema(message="All documents have been cleared from the index.")


# ---------------------------------------------------------------------------
# Session Management
# ---------------------------------------------------------------------------
@app.post(
    "/api/session/{session_id}/reset",
    response_model=MessageSchema,
    tags=["Chat"],
    summary="Reset conversation memory for a session",
)
async def reset_session(session_id: str):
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

