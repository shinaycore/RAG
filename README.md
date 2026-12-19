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
- [Testing](#testing)
- [Project structure](#project-structure)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [License](#license)

---

## Features
- Upload **several PDFs** and chat across all of them (the API can also restrict a question to one file with `filter_source`).
- **Source cards** with file name, page and similarity score for every excerpt sent to the model.
- **Multi-turn chat**: the last 5 exchanges are sent with each question.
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
3. **Chunk** each page into pieces of up to 300 tokens with LangChain's `RecursiveCharacterTextSplitter`, measuring length in tokens with `tiktoken`. Fragments under 15 tokens are dropped (`src/chunker.py`).
4. **Embed** each chunk with `BAAI/bge-small-en-v1.5` through the Hugging Face Inference API (`src/embedding.py`).
5. **Store** the vectors with their file name and page number in a ChromaDB collection using cosine distance (`src/vector_store.py`). Each workspace has its own collection.

**Chatting** (`src/chat_engine.py`), for each question:
1. Embed the question and retrieve the `TOP_K` most similar chunks from the workspace's collection.
2. Keep only chunks with similarity at least `SIMILARITY_THRESHOLD`.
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
| `HF_TOKEN` | *(empty)* | Hugging Face token for embeddings. Recommended: without it the API is heavily rate-limited. |
| `CHROMA_DB_PATH` | `data/chroma_db` | Where ChromaDB stores its data. |
| `WORKSPACE_TTL_HOURS` | `24` | Workspaces unused for this long are deleted. |
| `MAX_UPLOAD_MB` | `10` | Largest PDF accepted (larger gets HTTP 413). |
| `MAX_PDF_PAGES` | `200` | Most pages per PDF. |
| `MAX_DOCS_PER_WORKSPACE` | `5` | Most documents per workspace (more gets HTTP 409). |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `300`, `0` | Chunk length and overlap, in tokens. |
| `TOP_K`, `SIMILARITY_THRESHOLD` | `6`, `0.35` | Chunks retrieved per question, and the minimum similarity kept. |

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

## Testing

```bash
uv run pytest --cov          # 90 tests, about 95% coverage
uv run ruff check . && uv run ruff format --check .
```

The tests fake the Hugging Face and OpenRouter APIs, so they run offline in about 15 seconds and need no keys. `create_app()` takes the settings and the embedder / LLM client as arguments, so each test builds its own app with fakes and a temporary database.

| File | Covers |
|---|---|
| `tests/test_api.py` | Every route: workspace isolation, upload limits, file names, error codes, chat history, the paid-model guard, and that a slow request does not block others |
| `tests/test_text_processing.py` | PDF extraction, whitespace cleaning, chunk size limits and overlap |
| `tests/test_embedding_pipeline.py` | The embedder (with a fake HF client) and the ingestion pipeline, including failures |
| `tests/test_vector_store.py` | Search, filtering, deletion, workspace ids and idle-workspace expiry |
| `tests/test_chat.py` | Prompt building, session history and the similarity threshold |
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
  chunker.py          token-based recursive chunking
  embedding.py        Hugging Face Inference API embeddings
  vector_store.py     ChromaDB collections, one per workspace, with idle expiry
  chat_engine.py      retrieval, chat history and answer assembly
  prompt_builder.py   grounded system prompt and messages
  llm_client.py       OpenRouter client with free-model fallback
  errors.py           application errors and their HTTP status codes
static/               web UI (HTML, CSS, JavaScript)
tests/                offline pytest suite
scripts/              manual scripts that call live APIs
docs/images/          architecture diagram and screenshot
```

---

## Design decisions

- **Embeddings through an API, not a local model.** Running `bge-small` locally pulls in PyTorch, which does not fit comfortably in a free 512 MB instance. The Hugging Face Inference API keeps the container small; the trade-off is a network call per chunk.
- **Chunks of 300 tokens without overlap, split per page.** This keeps every chunk well under the embedding model's 512-token limit and makes page citations exact. The cost is that text spanning a page break is split. Overlap and cross-page chunks are planned, to be measured against a retrieval evaluation set.
- **Similarity threshold 0.35, chosen by hand.** Chunks below it are dropped so the model is not handed irrelevant text. It has not yet been tuned on labelled questions.
- **Free models with fallback.** Free OpenRouter models are often overloaded, so the client tries a short list of free alternatives. Paid models are never used as fallbacks, so a failure never bills anyone silently.
- **One collection per workspace.** Simple isolation for a shared public demo, without user accounts. Workspaces expire after a period of inactivity to bound disk use.

---

## Limitations

- Retrieval quality has not been measured yet: there is no labelled evaluation set.
- Follow-up questions are embedded on their own, so vague follow-ups ("what about its decoder?") can retrieve the wrong text.
- Each chunk is embedded with a separate API call, so large PDFs index slowly, and `HF_TOKEN` matters.
- Conversation history lives in memory and is lost on restart.
- Free OpenRouter models change over time; if the default disappears, set `OPENROUTER_MODEL`.
- Scanned PDFs without a text layer produce no text (there is no OCR).

---

## Contributing

Pull requests are welcome. Please run `uv run ruff check .`, `uv run ruff format .` and `uv run pytest` before opening one.

## License

MIT. See [LICENSE](LICENSE).
