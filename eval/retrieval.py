"""
Retrieval evaluation: does the right page come back for each question?

Indexes the papers in eval/docs/ with the app's own pipeline, asks every
question in eval/questions.jsonl, and reports Hit@k and MRR per configuration.
The correct pages are found automatically: those containing the question's
evidence phrase.

Embeddings use BAAI/bge-small-en-v1.5 run locally (fastembed), the same model
the app calls through the Hugging Face API, so no token is needed.

    uv run --group eval python -m eval.download
    uv run --group eval python -m eval.retrieval
"""

import json
import re
import statistics
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import chromadb
import pymupdf
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from src.chunker import TextChunker
from src.config import BGE_QUERY_PREFIX
from src.embedding import Embedder
from src.pipeline import IngestionPipeline
from src.vector_store import VectorStore

HERE = Path(__file__).parent
DOCS = HERE / "docs"
QUESTIONS = HERE / "questions.jsonl"
FOLLOWUPS = HERE / "followups.jsonl"
RESULTS = HERE / "results.md"
MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
K = 10
CHROMA = chromadb.EphemeralClient()


class LocalEmbedder(Embedder):
    """The app's Embedder (batching, query prefix) with a local model instead of the API."""

    _model: TextEmbedding | None = None
    _cache: dict[str, list[float]] = {}  # the same chunk text recurs across configurations

    def __init__(self, query_prefix: str = ""):
        self.model_name = MODEL
        self.batch_size = 32
        self.query_prefix = query_prefix
        self.max_retries = 0
        self.retry_wait_seconds = 0
        if LocalEmbedder._model is None:
            LocalEmbedder._model = TextEmbedding(MODEL)

    def _embed_batch(self, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        for text, vector in zip(missing, self._model.embed(missing), strict=True):
            self._cache[text] = vector.tolist()
        return [self._cache[t] for t in texts]

    def embed_query(self, query: str) -> list[float]:
        # Not cached, so the query time is real.
        return next(iter(self._model.embed([self.query_prefix + query]))).tolist()


@dataclass(frozen=True)
class Config:
    name: str
    chunk_size: int = 300
    overlap: int = 0
    across_pages: bool = False
    query_prefix: bool = False
    rerank: bool = False


def normalise(text: str) -> str:
    text = text.replace("-\n", "").replace("\ufb01", "fi").replace("\ufb02", "fl")
    return re.sub(r"\s+", " ", text).lower()


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    pages = {
        pdf.name: [normalise(p.get_text()) for p in pymupdf.open(pdf)] for pdf in sorted(DOCS.glob("*.pdf"))
    }
    questions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    for q in questions:
        if q["doc"]:
            q["gold"] = {i + 1 for i, text in enumerate(pages[q["doc"]]) if normalise(q["evidence"]) in text}
            if not q["gold"]:
                raise SystemExit(f"{q['id']}: evidence not found in {q['doc']}")
    return questions


def first_hit_rank(results: list[dict], q: dict) -> int | None:
    for rank, r in enumerate(results, 1):
        pages = set(range(r["page_number"], r["page_end"] + 1))
        if r["source"] == q["doc"] and pages & q["gold"]:
            return rank
    return None


def evaluate(config: Config, questions: list[dict], reranker: TextCrossEncoder | None) -> dict:
    embedder = LocalEmbedder(BGE_QUERY_PREFIX if config.query_prefix else "")
    # In-memory Chroma: nothing to clean up, and no locked files on Windows.
    store = VectorStore(client=CHROMA, collection_name=f"eval_{abs(hash(config))}")
    pipeline = IngestionPipeline(
        chunker=TextChunker(config.chunk_size, config.overlap, across_pages=config.across_pages),
        embedder=embedder,
        vector_store=store,
    )
    started = time.perf_counter()
    chunks = sum(pipeline.ingest_pdf(pdf).chunks_count for pdf in sorted(DOCS.glob("*.pdf")))
    index_seconds = time.perf_counter() - started

    ranks, top_scores, none_scores, query_ms = [], [], [], []
    for q in questions:
        started = time.perf_counter()
        results = store.search(embedder.embed_query(q["question"]), n_results=20 if config.rerank else K)
        if config.rerank and results:
            scores = list(reranker.rerank(q["question"], [r["text"] for r in results]))
            results = [r for _, r in sorted(zip(scores, results, strict=True), key=lambda p: -p[0])][:K]
        query_ms.append((time.perf_counter() - started) * 1000)
        top = results[0]["score"] if results else 0.0
        q.setdefault("runs", {})[config.name] = results
        if q["doc"]:
            ranks.append(first_hit_rank(results, q))
            top_scores.append(top)
        else:
            none_scores.append(top)

    n = len(ranks)
    return {
        "config": config,
        "chunks": chunks,
        "hit1": sum(r == 1 for r in ranks if r) / n,
        "hit3": sum(r <= 3 for r in ranks if r) / n,
        "hit5": sum(r <= 5 for r in ranks if r) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "missed": [
            q["id"] for q, r in zip([q for q in questions if q["doc"]], ranks, strict=True) if r is None
        ],
        "index_s": index_seconds,
        "query_ms": statistics.median(query_ms),
        "answerable_top": statistics.median(top_scores),
        "unanswerable_top": max(none_scores) if none_scores else None,
        "store": store,
        "embedder": embedder,
    }


CONFIGS = [
    Config("Baseline: 300 tokens, per page"),
    Config("+ BGE query prefix", query_prefix=True),
    Config("+ prefix, overlap 50", query_prefix=True, overlap=50),
    Config("+ prefix, across pages", query_prefix=True, across_pages=True),
    Config("+ prefix, across pages, overlap 50", query_prefix=True, across_pages=True, overlap=50),
    Config("+ prefix, across pages, 150 tokens", query_prefix=True, across_pages=True, chunk_size=150),
    Config("+ prefix, across pages, 200 tokens", query_prefix=True, across_pages=True, chunk_size=200),
    Config(
        "+ prefix, across pages, 200 tokens, overlap 40",
        query_prefix=True,
        across_pages=True,
        chunk_size=200,
        overlap=40,
    ),
    Config("+ prefix, across pages, 250 tokens", query_prefix=True, across_pages=True, chunk_size=250),
    Config("+ prefix, per page, 200 tokens", query_prefix=True, chunk_size=200),
    Config("+ prefix, across pages, 450 tokens", query_prefix=True, across_pages=True, chunk_size=450),
    # Last: the app's defaults (used by --quick).
    Config(
        "Chosen: prefix, across pages, 200 tokens, overlap 40",
        query_prefix=True,
        across_pages=True,
        chunk_size=200,
        overlap=40,
    ),
]


def table(rows: list[dict]) -> str:
    lines = [
        "| Configuration | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Missed | Query (median) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['config'].name} | {r['chunks']} | {r['hit1']:.2f} | {r['hit3']:.2f} | {r['hit5']:.2f} "
            f"| {r['mrr']:.3f} | {len(r['missed'])} | {r['query_ms']:.0f} ms |"
        )
    return "\n".join(lines)


def threshold_report(row: dict, questions: list[dict]) -> str:
    """For each cut-off: answerable questions whose correct page survives, unrelated ones fully rejected."""
    name = row["config"].name
    answerable = [q for q in questions if q["doc"]]
    unrelated = [q for q in questions if not q["doc"]]
    lines = [
        f"Similarity threshold, for '{name}':",
        "",
        "| Threshold | Correct page kept (of answerable) | Unrelated questions rejected |",
        "|---|---|---|",
    ]
    for t in (0.35, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
        kept = sum(
            first_hit_rank([r for r in q["runs"][name] if r["score"] >= t], q) is not None for q in answerable
        )
        rejected = sum(all(r["score"] < t for r in q["runs"][name]) for q in unrelated)
        lines.append(f"| {t:.2f} | {kept}/{len(answerable)} | {rejected}/{len(unrelated)} |")
    return "\n".join(lines)


def merged_search(store: VectorStore, embedder: Embedder, queries: list[str]) -> list[dict]:
    """Searches with each query and keeps every chunk's best score (what the app does for follow-ups)."""
    best: dict[str, dict] = {}
    for query in queries:
        for r in store.search(embedder.embed_query(query), n_results=K):
            key = r["text"]
            if key not in best or r["score"] > best[key]["score"]:
                best[key] = r
    return sorted(best.values(), key=lambda r: -r["score"])[:K]


def interleaved_search(store: VectorStore, embedder: Embedder, queries: list[str]) -> list[dict]:
    """Alternates between each query's results, skipping repeats (what the app does for follow-ups)."""
    lists = [store.search(embedder.embed_query(q), n_results=K) for q in queries]
    seen, out = set(), []
    for rank in range(K):
        for results in lists:
            if rank < len(results) and results[rank]["text"] not in seen:
                seen.add(results[rank]["text"])
                out.append(results[rank])
    return out[:K]


def followup_report(row: dict, questions: list[dict]) -> str:
    """
    Follow-ups need the previous question to be understood; a topic switch
    must not be hurt by it. Compares three queries for retrieval.
    """
    store, embedder = row["store"], row["embedder"]
    followups = load_questions(FOLLOWUPS)
    answerable = [q for q in questions if q["doc"]]
    # Topic switch: each question asked right after one about a different paper.
    switches = [
        {**q, "previous": answerable[(i + 10) % len(answerable)]["question"]}
        for i, q in enumerate(answerable)
    ]
    strategies = [
        ("Latest question only", lambda q: store.search(embedder.embed_query(q["question"]), n_results=K)),
        (
            "Previous + latest, joined",
            lambda q: store.search(embedder.embed_query(f"{q['previous']} {q['question']}"), n_results=K),
        ),
        (
            "Both searched, merged by score",
            lambda q: merged_search(store, embedder, [q["question"], f"{q['previous']} {q['question']}"]),
        ),
        (
            "Both searched, interleaved",
            lambda q: interleaved_search(
                store, embedder, [q["question"], f"{q['previous']} {q['question']}"]
            ),
        ),
    ]
    lines = [
        f"Conversation context, for '{row['config'].name}':",
        "",
        "Hit@6 = the correct page is among the 6 chunks the app sends to the LLM (TOP_K=6).",
        "",
        f"| Query sent to retrieval | Follow-ups ({len(followups)}): Hit@1 | Hit@6 "
        f"| Topic switches ({len(switches)}): Hit@1 | Hit@6 |",
        "|---|---|---|---|---|",
    ]
    for label, search in strategies:
        cells = []
        for group in (followups, switches):
            ranks = [first_hit_rank(search(q), q) for q in group]
            cells += [
                f"{sum(r == 1 for r in ranks if r)}/{len(group)}",
                f"{sum(r <= 6 for r in ranks if r)}/{len(group)}",
            ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def bge_token_report(row: dict) -> str:
    """Chunk lengths counted with BGE's own tokenizer: the model reads at most 512 tokens."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_pretrained(MODEL)
    tokenizer.no_truncation()
    texts = row["store"]._collection.get(include=["documents"])["documents"]
    lengths = sorted(len(tokenizer.encode(t).ids) for t in texts)
    return (
        f"BGE tokens per chunk, for '{row['config'].name}': median {lengths[len(lengths) // 2]}, "
        f"max {lengths[-1]} (model limit 512)"
    )


def main() -> None:
    if not list(DOCS.glob("*.pdf")):
        sys.exit("No PDFs in eval/docs. Run: uv run --group eval python -m eval.download")
    questions = load_questions()
    answerable = sum(1 for q in questions if q["doc"])
    print(f"{answerable} answerable and {len(questions) - answerable} unanswerable questions\n")

    configs = CONFIGS[-1:] if "--quick" in sys.argv else CONFIGS
    rows = [evaluate(c, questions, None) for c in configs]
    best = max(rows, key=lambda r: (r["mrr"], r["hit5"]))
    if "--quick" in sys.argv:
        print(table(rows))
        print(followup_report(best, questions))
        return
    reranker = TextCrossEncoder(RERANK_MODEL)
    rerank_config = replace(best["config"], name=best["config"].name + " + reranker", rerank=True)
    rows.append(evaluate(rerank_config, questions, reranker))

    report = "\n\n".join(
        [
            f"{answerable} answerable and {len(questions) - answerable} unrelated questions; "
            "Hit@k = the correct page is in the top k results.",
            table(rows),
            threshold_report(best, questions),
            followup_report(best, questions),
            bge_token_report(best),
        ]
    )
    print(report)
    for r in rows:
        print(f"\n{r['config'].name}: missed {r['missed'] or 'none'}")
        print(
            f"  top similarity: answerable median {r['answerable_top']:.3f}, "
            f"unanswerable max {r['unanswerable_top']:.3f}"
        )
    RESULTS.write_text(
        f"# Retrieval evaluation\n\nGenerated by `python -m eval.retrieval`.\n\n{report}\n", encoding="utf-8"
    )
    print(f"\nWritten to {RESULTS}")


if __name__ == "__main__":
    main()
