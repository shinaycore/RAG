# Manual scripts

These call the live Hugging Face and OpenRouter APIs, or read an existing local
database, so they are not part of the automated test suite in `tests/`.
Run them from the project root as modules, for example:

```bash
uv run python -m scripts.run_retrieval
```

| Script | What it does |
|---|---|
| `find_free_models.py` | Lists the free models OpenRouter currently offers |
| `check_models.py`, `check_working_models.py` | Sends a short prompt to a list of models and reports which respond |
| `inspect_chunks.py` | Searches one indexed PDF and prints the top chunks |
| `try_bge_prefix.py` | Compares retrieval with and without the BGE query prefix |
| `run_retrieval.py` | Runs one retrieval query against the local index |
| `run_e2e_qa.py`, `run_multi_qa.py` | Asks questions end to end (retrieval + LLM) and prints answers with sources |
