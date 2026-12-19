import json
import pymupdf
from pathlib import Path
from dataclasses import asdict

from src.models import Page
from config.logger import get_logger

log = get_logger(__name__)


def extract_text_from_pdf(
    source: str | Path | bytes,
    filename: str | None = None,
    max_pages: int | None = None,
) -> list[Page]:
    """
    Extracts text from a PDF, page by page.
    Supports either a file path (str/Path) or raw in-memory PDF bytes.
    Returns a list of Page objects.
    """
    if isinstance(source, bytes):
        doc_name = filename or "uploaded_document.pdf"
        log.info(f"Extracting text from in-memory PDF: {doc_name} ({len(source)} bytes)")
        try:
            doc = pymupdf.open(stream=source, filetype="pdf")
        except Exception as e:
            log.error(f"Failed to parse PDF bytes: {e}")
            raise ValueError(f"Invalid PDF stream: {e}") from e
    else:
        path = Path(source)
        if not path.exists():
            log.error(f"PDF Location Invalid: {path}")
            raise FileNotFoundError(f"No PDF found at: {path}")
        doc_name = filename or path.name
        log.info(f"Extracting text from PDF file: {path}")
        doc = pymupdf.open(path)

    if max_pages is not None and doc.page_count > max_pages:
        page_count = doc.page_count
        doc.close()
        raise ValueError(f"PDF has {page_count} pages; the limit is {max_pages}.")

    pages = []
    for page_num, page in enumerate(doc):
        text = page.get_text()
        pages.append(
            Page(page_number=page_num + 1, text=text, source=doc_name)
        )

    doc.close()
    log.info(f"Extracted {len(pages)} pages from {doc_name}")
    return pages


def save_pages_to_json(pages: list[Page], output_path: str | Path) -> None:
    """
    Saves Page objects to a JSON file, creating parent dirs if needed.
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    pages_as_dicts = [asdict(page) for page in pages]

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(pages_as_dicts, f, indent=2, ensure_ascii=False)

    log.info(f"Saved {len(pages)} pages to {output_file}")