"""Downloads the evaluation papers from arXiv into eval/docs/ (not committed: arXiv licence)."""

from pathlib import Path

import httpx

PAPERS = {
    "attention.pdf": "https://arxiv.org/pdf/1706.03762v7",  # Attention Is All You Need
    "bert.pdf": "https://arxiv.org/pdf/1810.04805v2",  # BERT
    "rag.pdf": "https://arxiv.org/pdf/2005.11401v4",  # Retrieval-Augmented Generation
}
DOCS = Path(__file__).parent / "docs"


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    for name, url in PAPERS.items():
        path = DOCS / name
        if path.exists():
            print(f"{name}: already downloaded")
            continue
        data = httpx.get(url, follow_redirects=True, timeout=120).content
        if not data.startswith(b"%PDF-"):
            raise SystemExit(f"{url} did not return a PDF")
        path.write_bytes(data)
        print(f"{name}: {len(data) // 1024} KB")


if __name__ == "__main__":
    main()
