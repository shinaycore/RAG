# RAG PDF Chat

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?logo=fastapi)
![License](https://img.shields.io/github/license/shinaycore/RAG)
![Last Commit](https://img.shields.io/github/last-commit/shinaycore/RAG)

![Demo Screenshot](demo_screenshot.png)

A lightweight **multi‑PDF conversational Retrieval‑Augmented Generation (RAG)** web app built with **FastAPI**, **ChromaDB**, and **LangChain**. Users can upload PDFs, have the documents indexed, and chat with the content using an LLM (OpenRouter via BYOK).

---

## Table of Contents
- [Features](#features)
- [Demo](#demo)
- [Architecture](#architecture)
- [Quick Start (local development)](#quick-start-local-development)
- [Environment Variables](#environment-variables)
- [Running the UI](#running-the-ui)
- [Deploy to Render](#deploy-to-render)
- [Testing & Linting](#testing--linting)
- [Contributing](#contributing)
- [License](#license)

---

## Features
- Upload **multiple PDFs** and index them automatically.
- Vector store powered by **ChromaDB** for fast similarity search.
- **Chat** UI with a typing‑animation placeholder and Gruvbox dark/light theme.
- **BYOK** (Bring‑Your‑Own‑Key) support for any OpenRouter‑compatible LLM.
- Docker‑friendly and ready for **Render** deployment.

---
## How it works

The application consists of three main components:

1. **Ingestion pipeline** – When a PDF is uploaded, `src/pipeline.py` extracts the pages, splits them into text chunks, creates embeddings using the configured LLM embedder, and stores the vectors in a **ChromaDB** collection (persisted on disk or a mounted volume).

2. **Chat engine** – `src/chat_engine.py` receives a user query, performs a similarity search against the ChromaDB index, retrieves the most relevant chunks, and passes them (along with the query) to the LLM via the OpenRouter client. The response is returned with source citations.

3. **Frontend UI** – The static files under `static/` (`index.html`, `styles.css`, `tokens.css`, `app.js`) provide a responsive chat interface. When you type a message, `app.js` creates a *typing* bubble, calls the `/api/chat` endpoint, then replaces the bubble with the answer and citation links.

FastAPI serves both the API endpoints (`/api/*`) and the static assets, so the entire stack runs as a single process on Render. The vector store lives on a persistent disk, allowing the indexed documents to survive redeploys.

---
## Architecture

![RAG Architecture](RAG_architecture.png)

---
## Demo
You can try a live demo hosted on Render: https://rag-system-q8hj.onrender.com

 
---

## Quick Start (local development)
```bash
# 1. Clone the repo
git clone https://github.com/shinaycore/RAG.git
cd RAG

# 2. Install Poetry (if you don't have it)
curl -sSL https://install.python-poetry.org | python3 -
# make sure ~/.local/bin is on your PATH

# 3. Install dependencies
poetry install

# 4. Create a .env file (see Environment Variables below)
cp .env.example .env   # edit the copy

# 5. Run the backend
poetry run uvicorn app:app --reload --host 127.0.0.1 --port 8000

# 6. Open the UI in a browser
open http://127.0.0.1:8000
```
The UI will show a sidebar with theme toggling, a PDF upload button, and a chat window.

---

## Environment Variables
| Variable | Description | Example |
|----------|-------------|---------|
| `OPENROUTER_API_KEY` | Your OpenRouter BYOK token (required for LLM calls). | `sk‑abc123…` |
| `CHROMA_DB_PATH` *(optional)* | Path to the persistent ChromaDB directory. Defaults to `./chroma`. | `/data/chroma` |
| `HOST` *(optional)* | Host address for FastAPI (defaults to `0.0.0.0`). | `0.0.0.0` |
| `PORT` *(optional)* | Port FastAPI should listen on (Render injects this). | `8000` |
| `OPENROUTER_MODEL` *(optional)* | Default chat model. Requests on the server's own key can only use this and the free fallbacks. | `google/gemma-4-31b-it:free` |
| `MAX_UPLOAD_MB` *(optional)* | Largest PDF accepted, in MB (larger uploads get HTTP 413). | `10` |
| `MAX_PDF_PAGES` *(optional)* | Most pages per PDF. | `200` |
| `MAX_DOCS_PER_WORKSPACE` *(optional)* | Most documents one workspace can hold. | `5` |
| `WORKSPACE_TTL_HOURS` *(optional)* | Workspaces unused for this long are deleted. | `24` |

**Workspaces.** Each browser gets a random workspace ID, sent in the `X-Workspace-ID` header (and as `workspace_id` in chat requests). Documents belong to one workspace, so visitors of a shared deployment cannot see or delete each other's files.

Create a `.env` file in the project root with the required keys:
```dotenv
OPENROUTER_API_KEY=sk-…
CHROMA_DB_PATH=./chroma
```
The project loads these values via `python-dotenv`.

---

## Running the UI
The static assets are served from `static/`. No extra build step is needed – just start the FastAPI server (see the Quick Start). The HTML file (`static/index.html`) references `tokens.css` for the Gruvbox palette and `styles.css` for layout.

---

## Deploy to Render
1. **Create a Render account** and link the GitHub repository `shinaycore/RAG`.
2. **Add a new Web Service**:
   - **Build Command**: `poetry install`
   - **Start Command**: `sh -c 'poetry run uvicorn app:app --host 0.0.0.0 --port $PORT'`
   - **Environment**: add `OPENROUTER_API_KEY` (set as a secret).
   - **Persistent Disk** (optional but recommended): attach a 5 GB disk and mount it at `/data`. Set `CHROMA_DB_PATH=/data/chroma` in the environment variables.
3. **Enable Auto‑Deploy** on the `main` branch so each push rebuilds the service.
4. After the first successful deploy, the service URL will be displayed (e.g., `https://my‑rag‑service.onrender.com`).
5. Test the live app – upload a PDF and ask a question.

*Note*: Render expects the process to bind to the `$PORT` variable; the quoted `sh -c …` wrapper ensures the variable is expanded.

---

## Testing & Linting
The repository includes a basic test suite (if you add one). Run it locally with:
```bash
poetry run pytest
```
You can also add a GitHub Action for CI:
```yaml
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.14'
      - name: Install Poetry
        run: curl -sSL https://install.python-poetry.org | python3 -
      - name: Install deps
        run: poetry install
      - name: Run tests
        run: poetry run pytest
```
Add the workflow file at `.github/workflows/ci.yml`.

---

## Contributing
Contributions are welcome! Please follow these steps:
1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/foo`).
3. Make your changes and ensure the test suite passes.
4. Open a Pull Request with a clear description of the change.
5. Follow the existing code style (PEP 8, `black`, `isort`).

---

## License
This project is licensed under the **MIT License** – see the `LICENSE` file for details.

