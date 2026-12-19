"""PDF extraction, whitespace cleaning and chunking."""

import pymupdf
import pytest

from conftest import make_pdf
from src.chunker import TextChunker
from src.models import Page
from src.text_extractor import extract_text_from_pdf
from src.text_preprocessing import TextPreprocessor

LONG_TEXT = " ".join(f"Sentence number {i} talks about attention and transformers." for i in range(200))


# --- extraction ----------------------------------------------------------------


def test_extracts_one_page_object_per_page_with_numbers_from_one():
    pages = extract_text_from_pdf(make_pdf(["First page text", "Second page text"]), filename="doc.pdf")
    assert [p.page_number for p in pages] == [1, 2]
    assert [p.source for p in pages] == ["doc.pdf", "doc.pdf"]
    assert "Second page" in pages[1].text


def test_extracts_from_a_file_path(tmp_path):
    path = tmp_path / "paper.pdf"
    path.write_bytes(make_pdf(["On disk"]))
    pages = extract_text_from_pdf(path)
    assert pages[0].source == "paper.pdf"
    assert "On disk" in pages[0].text


def test_missing_file_and_invalid_bytes_raise_clear_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_text_from_pdf(tmp_path / "missing.pdf")
    with pytest.raises(ValueError, match="Invalid PDF"):
        extract_text_from_pdf(b"not a pdf at all")


def test_page_limit_is_enforced():
    with pytest.raises(ValueError, match="limit is 1"):
        extract_text_from_pdf(make_pdf(["a", "b"]), max_pages=1)


# --- preprocessing --------------------------------------------------------------


def test_cleaning_collapses_whitespace_but_keeps_paragraphs():
    raw = "Title   with\tspaces  \n\n\n\n\nNext   paragraph   \n"
    assert TextPreprocessor().clean_text(raw) == "Title with spaces\n\nNext paragraph"


def test_clean_pages_keeps_metadata():
    page = Page(page_number=4, text="  a   b  ", source="x.pdf")
    [cleaned] = TextPreprocessor().clean_pages([page])
    assert (cleaned.page_number, cleaned.source, cleaned.text) == (4, "x.pdf", "a b")
    assert page.text == "  a   b  "  # the input is not modified


# --- chunking ---------------------------------------------------------------------


def test_no_chunk_exceeds_the_token_limit():
    chunker = TextChunker(chunk_size=50, chunk_overlap=0)
    chunks = chunker.chunk_pages([Page(page_number=1, text=LONG_TEXT, source="a.pdf")])
    assert len(chunks) > 10
    assert max(chunker._token_length(c.text) for c in chunks) <= 50


def test_chunks_keep_page_and_source_and_get_unique_ids():
    pages = [Page(page_number=n, text=LONG_TEXT, source="a.pdf") for n in (1, 2)]
    chunks = TextChunker(chunk_size=100).chunk_pages(pages)
    assert {c.page_number for c in chunks} == {1, 2}
    assert {c.source for c in chunks} == {"a.pdf"}
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_tiny_fragments_are_dropped():
    pages = [Page(page_number=1, text="Page 7", source="a.pdf")]
    assert TextChunker().chunk_pages(pages) == []


def test_overlap_repeats_text_between_neighbouring_chunks():
    page = Page(page_number=1, text=LONG_TEXT, source="a.pdf")
    plain = TextChunker(chunk_size=60, chunk_overlap=0).chunk_pages([page])
    overlapping = TextChunker(chunk_size=60, chunk_overlap=20).chunk_pages([page])
    assert len(overlapping) > len(plain)
    first_end = overlapping[0].text.split()[-3:]
    assert " ".join(first_end) in overlapping[1].text


def test_blank_pdf_page_yields_no_text():
    doc = pymupdf.open()
    doc.new_page()
    pages = extract_text_from_pdf(doc.tobytes())
    assert pages[0].text.strip() == ""


# --- chunks across pages -------------------------------------------------------------


def test_across_pages_keeps_a_paragraph_that_continues_on_the_next_page_together():
    pages = [
        Page(page_number=1, text="Intro text. The method works by first encoding the", source="a.pdf"),
        Page(page_number=2, text="query and then searching the index for neighbours.", source="a.pdf"),
    ]
    [chunk] = TextChunker(chunk_size=100, across_pages=True).chunk_pages(pages)
    assert "encoding the" in chunk.text and "query and then" in chunk.text
    assert (chunk.page_number, chunk.page_end) == (1, 2)

    # Split page by page, each half is a tiny fragment and is dropped entirely.
    assert TextChunker(chunk_size=100, across_pages=False).chunk_pages(pages) == []
    per_page = TextChunker(chunk_size=100, across_pages=False).chunk_pages(pages, min_chunk_tokens=1)
    assert [c.page_number for c in per_page] == [1, 2]


def test_across_pages_page_ranges_match_the_text():
    pages = [
        Page(page_number=n, text=f"Page {n} marker. " + LONG_TEXT[:600], source="a.pdf") for n in (1, 2, 3)
    ]
    chunks = TextChunker(chunk_size=60, across_pages=True).chunk_pages(pages)
    assert {c.page_number for c in chunks} == {1, 2, 3}
    for c in chunks:
        last = c.page_end or c.page_number
        for n in (1, 2, 3):
            if f"Page {n} marker" in c.text:
                assert c.page_number <= n <= last


def test_across_pages_never_mixes_documents():
    pages = [Page(page_number=1, text=LONG_TEXT[:300], source=s) for s in ("a.pdf", "b.pdf")]
    chunks = TextChunker(chunk_size=200, across_pages=True).chunk_pages(pages)
    assert sorted(c.source for c in chunks) == ["a.pdf", "b.pdf"]


def test_across_pages_page_ranges_stay_correct_with_overlap():
    # LangChain's own start offsets are -1 for many overlapping chunks, which
    # used to label them with the document's last page.
    pages = [
        Page(page_number=n, text=f"Page {n} marker. " + LONG_TEXT[:900], source="a.pdf") for n in range(1, 6)
    ]
    chunks = TextChunker(chunk_size=80, chunk_overlap=30, across_pages=True).chunk_pages(pages)
    full = "\n\n".join(p.text for p in pages)
    for c in chunks:
        assert c.text in full
        for n in range(1, 6):
            if f"Page {n} marker" in c.text:
                assert c.page_number <= n <= (c.page_end or c.page_number)
    assert [c.page_number for c in chunks] == sorted(c.page_number for c in chunks)
