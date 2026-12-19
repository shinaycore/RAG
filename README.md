# RAG PDF Chat

[![CI](https://github.com/shinaycore/RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/shinaycore/RAG/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?logo=fastapi)
![License](https://img.shields.io/github/license/shinaycore/RAG)
![Last Commit](https://img.shields.io/github/last-commit/shinaycore/RAG)

![Demo screenshot](docs/images/demo_screenshot.png)

A multi-PDF conversational **Retrieval-Augmented Generation (RAG)** web app. Upload PDFs, ask questions in a chat, and get answers grounded in your documents, with the source file and page for every excerpt used.

Built with **FastAPI**, **ChromaDB**, **Hugging Face** embeddings (`BAAI/bge-small-en-v1.5`) and **OpenRouter** LLMs. You can bring your own OpenRouter key.

**Live demo:** https://rag-system-q8hj.onrender.com. It runs on Render's free plan, which sleeps after 15 minutes without visitors, so the first request after that can take about a minute.

---

## Contents
- [Features](#features)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [API](#api)
- [Deploy to Render](#deploy-to-render)
- [Retrieval evaluation](#retrieval-evaluation)
- [Testing](#testing)
- [Project structure](#project-structure)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [License](#license)

---

## Features
- Upload **several PDFs** and chat across all of them (the API can also restrict a question to one file with `filter_source`).
- **Source cards** with file name, page and similarity score for every excerpt sent to the model.
- **Multi-turn chat**: the last 5 exchanges are sent with each question, and follow-ups ("and the decoder?") are searched together with the previous question.
- **Measured retrieval**: chunking, the query prefix, the similarity threshold and follow-up handling were chosen with a labelled question set ([results](eval/results.md)).
- **Bring your own key**: paste an OpenRouter key in the UI, or set one on the server.
- **Free models by default**, with automatic fallback to other free models when one is overloaded.
- **Private workspaces**: each browser gets its own document collection, so visitors of a shared deployment cannot see or delete each other's files.
- **Upload limits** on size, page count and number of documents, with clear error messages.
- Chat UI with a Gruvbox dark/light theme.

---

## How it works

![Architecture](docs/images/architecture.png)

**Indexing** (`src/pipeline.py`), when a PDF is uploaded:
1. **Extract** the text page by page with PyMuPDF (`src/text_extractor.py`).
2. **Clean** whitespace while keeping the paragraph structure (`src/text_preprocessing.py`).
3. **Chunk** the whole document into pieces of up to 200 tokens with 40 tokens of overlap, using LangChain's `RecursiveCharacterTextSplitter` with `tiktoken` lengths. Chunks may continue across a page break; each records the pages it covers. Fragments under 15 tokens are dropped (`src/chunker.py`).
4. **Embed** the chunks with `BAAI/bge-small-en-v1.5` through the Hugging Face Inference API, 32 per request, retrying on rate limits and server errors (`src/embedding.py`).
5. **Store** the vectors with their file name, page range and the file's SHA-256 in a ChromaDB collection using cosine distance (`src/vector_store.py`). Each workspace has its own collection. Re-uploading the same file under another name is skipped, and replacing a document removes the old version only once the new one is indexed.

**Chatting** (`src/chat_engine.py`), for each question:
1. Embed the question with BGE's query instruction (`Represent this sentence for searching relevant passages: `) and retrieve the `TOP_K` most similar chunks from the workspace's collection. For a follow-up, also search with the previous question + the new one, and alternate between the two result lists.
2. Keep only chunks with similarity at least `SIMILARITY_THRESHOLD` (0.6), so an unrelated question sends no excerpts and the model says the documents don't cover it.
3. Build the prompt: instructions to answer only from the excerpts, the numbered excerpts, the recent chat history and the question (`src/prompt_builder.py`).
4. Call the OpenRouter chat API, falling back to other free models on errors or timeouts (`src/llm_client.py`).
5. Return the answer and the source cards. If the excerpts don't cover the question, the model is told to say so instead of guessing.

FastAPI serves both the API (`/api/*`) and the static frontend (`static/`), so the whole app runs as one process.

---

## Quick start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/shinaycore/RAG.git
cd RAG

uv sync                      # creates .venv with the app and dev dependencies
cp .env.example .env         # then fill in what you need (see Configuration)

uv run uvicorn app:app --reload --port 8000
```

Open http://127.0.0.1:8000, upload a PDF, and ask a question. If no server key is set, click **Bring your own key** and paste an OpenRouter key.

There are also two command-line entry points:

```bash
uv run python main.py        # index every PDF in ./assets (creates a sample PDF if empty)
uv run python chat.py        # chat with the indexed PDFs in the terminal
```

---

## Configuration

Settings are read from environment variables or `.env` by `src/config.py`. All are optional; [`.env.example`](.env.example) lists every one with its default.

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | *(empty)* | Server-side key, used when a visitor gives no key. On a public deploy, every chat without a user key is billed to this key. |
| `OPENROUTER_MODEL` | `google/gemma-4-31b-it:free` | Default chat model. Requests on the server key can only use this and the free fallbacks. |
| `HF_TOKEN` | *(empty)* | Hugging Face token for embeddings. **Required**: the Inference API rejects requests without one (HTTP 401). |
| `EMBEDDING_BATCH_SIZE` | `32` | Chunks embedded per API request. |
| `EMBEDDING_QUERY_PREFIX` | BGE's query instruction | Put in front of questions before embedding. Set it empty for a model that needs none. |
| `CHROMA_DB_PATH` | `data/chroma_db` | Where ChromaDB stores its data. |
| `WORKSPACE_TTL_HOURS` | `24` | Workspaces unused for this long are deleted. |
| `MAX_UPLOAD_MB` | `10` | Largest PDF accepted (larger gets HTTP 413). |
| `MAX_PDF_PAGES` | `200` | Most pages per PDF. |
| `MAX_DOCS_PER_WORKSPACE` | `5` | Most documents per workspace (more gets HTTP 409). |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `200`, `40` | Chunk length and overlap, in tokens. |
| `CHUNK_ACROSS_PAGES` | `true` | Chunk each document as one text, so chunks can continue across pages. |
| `TOP_K`, `SIMILARITY_THRESHOLD` | `6`, `0.6` | Chunks retrieved per question, and the minimum similarity kept. |
| `USE_PREVIOUS_QUESTION` | `true` | Also search follow-ups together with the previous question. |

Changing the chunk settings affects documents uploaded afterwards; re-upload a document to re-chunk it.

---

## API

Interactive docs are at `/docs` when the app is running.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/upload` | Upload and index PDFs (multipart field `files`) |
| `GET` | `/api/documents` | List the workspace's documents and chunk counts |
| `DELETE` | `/api/documents/{filename}` | Remove one document from the workspace |
| `DELETE` | `/api/documents` | Remove all documents from the workspace |
| `POST` | `/api/chat` | Ask a question; returns the answer and source cards |
| `POST` | `/api/session/{session_id}/reset` | Clear a conversation's history |
| `GET` | `/api/health` | Health check |

Document requests need an `X-Workspace-ID` header (16–64 letters, digits or dashes). Chat requests send it as `workspace_id`, together with `session_id` for the conversation. The web UI creates both and keeps them in the browser.

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is multi-head attention?",
       "session_id": "sess_0123456789abcdef",
       "workspace_id": "0f6c1d2e-7a3b-4c5d-9e8f-001122334455",
       "api_key": "sk-or-..."}'
```

Errors return JSON with a `detail` message: 400 (missing key or bad input), 401 (invalid OpenRouter key), 409 (document limit), 413 (file too large), 415 (not a PDF), 422 (invalid fields) and 502 (all models failed).

---

## Deploy to Render

The app deploys as a Docker web service using the repository's `Dockerfile`:

1. In Render, create a **Web Service** from this repository and choose the **Docker** runtime.
2. Add environment variables: `HF_TOKEN` (recommended), and `OPENROUTER_API_KEY` only if you are happy to pay for visitors' requests. Otherwise visitors bring their own key.
3. Render sets `PORT`, and the container listens on it.

On the **free plan there is no persistent disk**: indexed documents are lost whenever the service restarts or sleeps. Attach a disk on a paid plan and set `CHROMA_DB_PATH` to a path on it to keep them.

---

## Retrieval evaluation

`eval/` measures whether retrieval finds the right page. It indexes three public papers (Attention Is All You Need, BERT, RAG) with the app's own pipeline and asks 30 questions with a known answer page, 5 unrelated questions, and 10 follow-ups. The correct pages are found automatically: those containing each question's evidence phrase. Embeddings run locally with the same model (via `fastembed`), so no token is needed.

```bash
uv run --group eval python -m eval.download    # fetch the papers from arXiv
uv run --group eval python -m eval.retrieval   # all configurations, writes eval/results.md
```

What it showed (full tables in [eval/results.md](eval/results.md)):

| Change | Result |
|---|---|
| Chunks of 200 tokens + 40 overlap, across pages, with the BGE query prefix | Correct page ranked first for **67%** of questions, up from 43%; MRR 0.60 → 0.73. Top-5 unchanged at 80%. |
| Similarity threshold 0.35 → **0.6** | Unrelated questions with excerpts sent to the model: 5/5 → 0/5. Answerable questions losing their correct page: none. |
| Follow-ups searched with the previous question, results alternated | Correct page among the 6 excerpts: 5/10 → 7/10 follow-ups. Questions on a new topic unaffected (24/30 either way). Simply joining the two questions instead hurt them: 24/30 → 14/30. |
| Cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) | MRR 0.733 → 0.738 for +640 ms per question on CPU. **Not adopted.** |
| Batched embedding (32 per request) | 3-4 requests per paper instead of 69-121. |

The set is small, so differences of one or two questions are noise; the evaluation is there to catch large effects and regressions. It also found a bug while this was built: with overlap, LangChain's start offsets are -1 for many chunks, which mislabelled their pages (now covered by a test).

---

## Testing

```bash
uv run pytest --cov          # 106 tests, about 95% coverage
uv run ruff check . && uv run ruff format --check .
```

The tests fake the Hugging Face and OpenRouter APIs, so they run offline in about 15 seconds and need no keys. `create_app()` takes the settings and the embedder / LLM client as arguments, so each test builds its own app with fakes and a temporary database.

| File | Covers |
|---|---|
| `tests/test_api.py` | Every route: workspace isolation, upload limits, file names, error codes, chat history, the paid-model guard, and that a slow request does not block others |
| `tests/test_text_processing.py` | PDF extraction, whitespace cleaning, chunk sizes, overlap, and page ranges of chunks that cross pages |
| `tests/test_embedding_pipeline.py` | The embedder (batching, retries, query prefix, with a fake HF client) and the ingestion pipeline: failures, duplicates by content, safe replacement |
| `tests/test_vector_store.py` | Search, filtering, deletion, workspace ids and idle-workspace expiry |
| `tests/test_chat.py` | Prompt building, session history, the similarity threshold and follow-up retrieval |
| `tests/test_llm_client.py` | Model fallback, timeouts, invalid keys and removal of reasoning text |
| `tests/test_config.py` | Settings from defaults, environment and `.env` |

GitHub Actions runs lint, the tests on Python 3.12 and 3.14 (failing below 80% coverage), and a Docker build that starts the container and checks it responds.

`scripts/` holds manual checks that call the live APIs, such as listing free OpenRouter models or running sample questions end to end. See [scripts/README.md](scripts/README.md).

---

## Project structure

```
app.py                FastAPI app: routes, upload limits, workspaces, error handling
main.py, chat.py      command-line indexing and chat
src/
  config.py           all settings (environment / .env)
  pipeline.py         indexing: extract -> clean -> chunk -> embed -> store
  text_extractor.py   PDF text extraction (PyMuPDF)
  text_preprocessing.py  whitespace clean-up
  chunker.py          token-based chunking, optionally across pages
  embedding.py        batched Hugging Face Inference API embeddings with retries
  vector_store.py     ChromaDB collections, one per workspace, with idle expiry
  chat_engine.py      retrieval, chat history and answer assembly
  prompt_builder.py   grounded system prompt and messages
  llm_client.py       OpenRouter client with free-model fallback
  errors.py           application errors and their HTTP status codes
static/               web UI (HTML, CSS, JavaScript)
tests/                offline pytest suite
eval/                 retrieval evaluation: questions, scripts, results
scripts/              manual scripts that call live APIs
docs/images/          architecture diagram and screenshot
```

---

## Design decisions

- **Embeddings through an API, not a local model.** Running `bge-small` in the server would add the model and an inference runtime to a free 512 MB instance. The Hugging Face Inference API keeps the container small; the trade-off is a network dependency and the need for `HF_TOKEN`. (The evaluation runs the same model locally.)
- **Chunks of 200 tokens with 40 overlap, across pages.** Chosen by the evaluation over 150, 250, 300 and 450 tokens and per-page splitting. Lengths are counted with `tiktoken`; with BGE's own tokenizer the longest chunk is 216 tokens, well under the model's 512-token limit, so nothing is truncated. Citations give a page range when a chunk crosses a page.
- **Similarity threshold 0.6, chosen on labelled questions.** Chunks below it are dropped. 0.6 and 0.65 both kept every found answer and rejected every unrelated question; 0.6 leaves more margin for answerable questions with weaker matches.
- **No reranker, no LLM rewriting of follow-ups.** A reranker barely changed the results for about 0.6 s per question. Rewriting follow-ups with the LLM would add a second free-model call (and its rate limit) to every follow-up; the cheaper search-both approach recovered most of the misses.
- **Free models with fallback.** Free OpenRouter models are often overloaded, so the client tries a short list of free alternatives. Paid models are never used as fallbacks, so a failure never bills anyone silently.
- **One collection per workspace.** Simple isolation for a shared public demo, without user accounts. Workspaces expire after a period of inactivity to bound disk use.

---

## Limitations

- The evaluation set is small (three papers, 45 questions), so it shows large effects only. 4 of the 30 questions still don't get their page in the top 10, mostly where the question's wording differs from the paper's.
- Answer quality is not measured yet, only retrieval.
- Some follow-ups still retrieve the wrong text (3 of 10 in the evaluation).
- Conversation history lives in memory and is lost on restart.
- Free OpenRouter models change over time; if the default disappears, set `OPENROUTER_MODEL`.
- Scanned PDFs without a text layer produce no text (there is no OCR).

---

## Contributing

Pull requests are welcome. Please run `uv run ruff check .`, `uv run ruff format .` and `uv run pytest` before opening one.

## License

MIT. See [LICENSE](LICENSE).
