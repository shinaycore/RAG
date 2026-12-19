from pathlib import Path

import pymupdf

from config.logger import get_logger
from src.pipeline import IngestionPipeline

log = get_logger(__name__)


def create_sample_pdf_if_empty(assets_dir: Path) -> Path:
    """Creates a sample PDF if no PDFs exist in the assets directory."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    pdf_files = list(assets_dir.glob("*.pdf"))
    if pdf_files:
        return pdf_files[0]

    sample_pdf_path = assets_dir / "sample_guide.pdf"
    doc = pymupdf.open()

    page1 = doc.new_page()
    page1.insert_text(
        (50, 72),
        "Retrieval-Augmented Generation (RAG) Architecture\n\n"
        "Retrieval-Augmented Generation enhances Large Language Models by retrieving "
        "relevant knowledge chunks from an external vector database like ChromaDB before "
        "generating responses. This mitigates hallucinations and allows models to answer "
        "domain-specific questions using private documents.",
        fontsize=12,
    )

    page2 = doc.new_page()
    page2.insert_text(
        (50, 72),
        "Vector Embeddings and Semantic Search\n\n"
        "Text embeddings are dense numerical vector representations of text strings. "
        "By calculating cosine similarity between query embeddings and chunk embeddings, "
        "the RAG system retrieves the top-k most semantically relevant passages.",
        fontsize=12,
    )

    doc.save(str(sample_pdf_path))
    doc.close()
    log.info(f"Created sample PDF at: {sample_pdf_path}")
    return sample_pdf_path


def main():
    assets_dir = Path("assets")
    create_sample_pdf_if_empty(assets_dir)

    pdf_files = list(assets_dir.glob("*.pdf"))
    log.info(f"Found {len(pdf_files)} PDF file(s) in '{assets_dir}': {[f.name for f in pdf_files]}")

    # Initialize the core ingestion pipeline
    pipeline = IngestionPipeline(save_debug_dumps=True)

    # Ingest multiple PDFs
    results = pipeline.ingest_multiple_pdfs(pdf_files, overwrite=False)

    for res in results:
        log.info(
            f"Result for source '{res.source}': Status={res.status}, Pages={res.pages_count}, Chunks={res.chunks_count}, Time={res.duration_seconds}s"
        )

    # Display database collection stats
    stats = pipeline.get_stats()
    log.info(f"Vector Database Stats: {stats}")


if __name__ == "__main__":
    main()
