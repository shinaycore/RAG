import bisect
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.logger import get_logger
from src.models import Chunk, Page

log = get_logger(__name__)

PAGE_SEPARATOR = "\n\n"


class TextChunker:
    """
    Splits pages into chunks of at most `chunk_size` tokens.

    With `across_pages=True` the whole document is split as one text, so a
    paragraph that continues on the next page stays in one chunk; each chunk
    records the first and last page it covers. Otherwise every page is split
    on its own.
    """

    def __init__(
        self,
        chunk_size: int = 300,
        chunk_overlap: int = 0,
        across_pages: bool = False,
        length_function: Callable[[str], int] | None = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.across_pages = across_pages
        self._tokenizer = tiktoken.get_encoding("cl100k_base")
        self._length = length_function or self._token_length

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=self._length,
        )

        log.info(
            f"TextChunker initialized (chunk_size={chunk_size}, chunk_overlap={chunk_overlap}, "
            f"across_pages={across_pages})"
        )

    def _token_length(self, text: str) -> int:
        """Counts tokens instead of characters, so chunks stay under the embedding model's limit."""
        return len(self._tokenizer.encode(text))

    def chunk_pages(self, pages: list[Page], min_chunk_tokens: int = 15) -> list[Chunk]:
        log.info(f"Chunking {len(pages)} pages")
        if self.across_pages:
            candidates = self._chunk_document(pages)
        else:
            candidates = [
                Chunk(text=text, page_number=page.page_number, source=page.source)
                for page in pages
                for text in self._splitter.split_text(page.text)
            ]

        chunks = [c for c in candidates if self._length(c.text) >= min_chunk_tokens]
        skipped = len(candidates) - len(chunks)
        log.info(f"Produced {len(chunks)} chunks from {len(pages)} pages ({skipped} tiny fragments skipped)")
        return chunks

    def _chunk_document(self, pages: list[Page]) -> list[Chunk]:
        """Splits the joined pages and maps each chunk back to its page range."""
        by_source: dict[str, list[Page]] = {}
        for page in pages:
            by_source.setdefault(page.source, []).append(page)

        chunks: list[Chunk] = []
        for source, doc_pages in by_source.items():
            starts: list[int] = []  # character offset where each page begins
            parts: list[str] = []
            offset = 0
            for page in doc_pages:
                starts.append(offset)
                parts.append(page.text)
                offset += len(page.text) + len(PAGE_SEPARATOR)
            full_text = PAGE_SEPARATOR.join(parts)

            # Find each chunk's position ourselves: LangChain's add_start_index
            # returns -1 for many chunks when overlap is on.
            cursor = 0
            for text in self._splitter.split_text(full_text):
                begin = full_text.find(text, cursor)
                if begin < 0:  # not expected; fall back to a search from the start
                    begin = max(full_text.find(text), 0)
                cursor = begin + 1
                end = begin + max(len(text) - 1, 0)
                first = doc_pages[bisect.bisect_right(starts, begin) - 1].page_number
                last = doc_pages[bisect.bisect_right(starts, end) - 1].page_number
                chunks.append(
                    Chunk(
                        text=text,
                        page_number=first,
                        source=source,
                        page_end=last if last != first else None,
                    )
                )
        return chunks


def save_chunks_to_json(chunks: list[Chunk], output_path: str | Path) -> None:
    """
    Saves Chunk objects to a JSON file, creating parent dirs if needed.
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    chunks_as_dicts = [asdict(chunk) for chunk in chunks]

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(chunks_as_dicts, f, indent=2, ensure_ascii=False)

    log.info(f"Saved {len(chunks)} chunks to {output_file}")
