import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from config.logger import get_logger
from src.chunker import TextChunker, save_chunks_to_json
from src.config import get_settings
from src.embedding import Embedder, save_embeddings_to_json
from src.text_extractor import extract_text_from_pdf, save_pages_to_json
from src.text_preprocessing import TextPreprocessor
from src.vector_store import VectorStore

log = get_logger(__name__)


@dataclass(slots=True)
class IngestionResult:
    source: str
    pages_count: int
    chunks_count: int
    status: str  # "success" | "skipped" | "failed"
    error_message: str | None = None
    duration_seconds: float = 0.0


class IngestionPipeline:
    """
    Coordinates multi-PDF document ingestion:
    PDF Extraction -> Text Cleaning -> Token Chunking -> Embedding -> Vector DB.
    """

    def __init__(
        self,
        preprocessor: TextPreprocessor | None = None,
        chunker: TextChunker | None = None,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
        save_debug_dumps: bool = False,
        max_pages: int | None = None,
    ):
        settings = get_settings()
        self.preprocessor = preprocessor or TextPreprocessor()
        self.chunker = chunker or TextChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            across_pages=settings.chunk_across_pages,
        )
        self.embedder = embedder or Embedder()
        self.vector_store = vector_store or VectorStore()
        self.save_debug_dumps = save_debug_dumps
        self.max_pages = max_pages or settings.max_pdf_pages

        log.info("IngestionPipeline initialized successfully")

    def ingest_pdf(
        self,
        source: str | Path | bytes,
        filename: str | None = None,
        overwrite: bool = False,
        vector_store: VectorStore | None = None,
    ) -> IngestionResult:
        """
        Ingests a single PDF file (either from a path or raw bytes) into
        `vector_store`, or the pipeline's default store if none is given.
        """
        start_time = time.time()
        store = vector_store or self.vector_store

        # Determine source identifier name
        if isinstance(source, bytes):
            doc_name = filename or f"upload_{uuid4().hex[:8]}.pdf"
        else:
            path = Path(source)
            doc_name = filename or path.name

        log.info(f"Starting ingestion for: {doc_name}")

        def skipped(message: str) -> IngestionResult:
            log.warning(f"Skipping '{doc_name}': {message}")
            return IngestionResult(
                source=doc_name,
                pages_count=0,
                chunks_count=0,
                status="skipped",
                error_message=message,
                duration_seconds=round(time.time() - start_time, 2),
            )

        # Duplicates: the same name, or the same file content under another name.
        replacing = store.has_source(doc_name)
        if replacing and not overwrite:
            return skipped(f"Document '{doc_name}' is already indexed. Use overwrite=True to replace.")
        data = source if isinstance(source, bytes) else Path(source).read_bytes()
        content_hash = hashlib.sha256(data).hexdigest()
        same_content = store.find_by_hash(content_hash)
        if same_content and same_content != doc_name:
            return skipped(
                f"'{doc_name}' has the same content as '{same_content}', which is already indexed."
            )

        try:
            # 1. Extraction
            pages = extract_text_from_pdf(source, filename=doc_name, max_pages=self.max_pages)
            if not pages:
                log.warning(f"No pages extracted from: {doc_name}")
                return IngestionResult(
                    source=doc_name,
                    pages_count=0,
                    chunks_count=0,
                    status="failed",
                    error_message="No pages could be extracted from the document.",
                    duration_seconds=round(time.time() - start_time, 2),
                )

            # 2. Preprocessing / Cleaning
            cleaned_pages = self.preprocessor.clean_pages(pages)

            if self.save_debug_dumps:
                dump_path = Path("data/extracted") / f"{Path(doc_name).stem}_{uuid4().hex[:6]}.json"
                save_pages_to_json(cleaned_pages, dump_path)

            # 3. Chunking
            chunks = self.chunker.chunk_pages(cleaned_pages)
            if not chunks:
                log.warning(f"No chunks generated for: {doc_name}")
                return IngestionResult(
                    source=doc_name,
                    pages_count=len(pages),
                    chunks_count=0,
                    status="failed",
                    error_message="Document produced 0 text chunks after filtering.",
                    duration_seconds=round(time.time() - start_time, 2),
                )

            if self.save_debug_dumps:
                dump_path = Path("data/chunked") / f"{Path(doc_name).stem}_chunks_{uuid4().hex[:6]}.json"
                save_chunks_to_json(chunks, dump_path)

            # 4. Embedding
            embeddings = self.embedder.embed_chunks(chunks)

            if self.save_debug_dumps:
                dump_path = Path("data/embedded") / f"{Path(doc_name).stem}_embeddings_{uuid4().hex[:6]}.json"
                save_embeddings_to_json(chunks, embeddings, dump_path)

            # 5. Vector Store Persistence. An old version is removed only now, so
            # a failed re-upload leaves it in place.
            if replacing:
                log.info(f"Replacing existing entries for: {doc_name}")
                store.delete_source(doc_name)
            store.add_chunks(chunks, embeddings, content_hash=content_hash)

            duration = round(time.time() - start_time, 2)
            log.info(
                f"Successfully ingested '{doc_name}': {len(pages)} pages, {len(chunks)} chunks in {duration}s"
            )

            return IngestionResult(
                source=doc_name,
                pages_count=len(pages),
                chunks_count=len(chunks),
                status="success",
                duration_seconds=duration,
            )

        except Exception as e:
            duration = round(time.time() - start_time, 2)
            log.exception(f"Ingestion failed for '{doc_name}': {e}")
            return IngestionResult(
                source=doc_name,
                pages_count=0,
                chunks_count=0,
                status="failed",
                error_message=str(e),
                duration_seconds=duration,
            )

    def ingest_multiple_pdfs(
        self,
        sources: list[str | Path | bytes | tuple[bytes, str]],
        overwrite: bool = False,
    ) -> list[IngestionResult]:
        """
        Ingests multiple PDF files sequentially or batch-wise.
        Accepts paths, raw bytes, or (bytes, filename) tuples.
        """
        results: list[IngestionResult] = []
        log.info(f"Ingesting batch of {len(sources)} documents")

        for item in sources:
            if isinstance(item, tuple):
                pdf_bytes, filename = item
                result = self.ingest_pdf(pdf_bytes, filename=filename, overwrite=overwrite)
            else:
                result = self.ingest_pdf(item, overwrite=overwrite)
            results.append(result)

        successful = sum(1 for r in results if r.status == "success")
        log.info(f"Batch ingestion complete: {successful}/{len(sources)} documents ingested successfully")
        return results

    def get_indexed_documents(self) -> list[str]:
        """Returns list of currently indexed PDF filenames."""
        return self.vector_store.get_indexed_sources()

    def get_stats(self) -> dict:
        """Returns collection stats."""
        return self.vector_store.get_stats()

    def clear_all(self) -> None:
        """Clears all indexed documents from the vector store."""
        self.vector_store.clear()
