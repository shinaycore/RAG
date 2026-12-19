from src.config import DEFAULT_CHAT_MODEL, Settings


def test_defaults(monkeypatch):
    for name in (
        "OPENROUTER_MODEL",
        "CHROMA_DB_PATH",
        "MAX_UPLOAD_MB",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "CHUNK_ACROSS_PAGES",
        "SIMILARITY_THRESHOLD",
        "EMBEDDING_QUERY_PREFIX",
    ):
        monkeypatch.delenv(name, raising=False)
    s = Settings(_env_file=None)
    assert s.openrouter_model == DEFAULT_CHAT_MODEL
    assert s.chroma_db_path == "data/chroma_db"
    assert s.max_upload_bytes == 10 * 1024 * 1024
    # Retrieval defaults chosen with eval/ (see eval/results.md).
    assert (s.chunk_size, s.chunk_overlap, s.chunk_across_pages) == (200, 40, True)
    assert s.similarity_threshold == 0.6
    assert s.embedding_query_prefix.startswith("Represent this sentence")


def test_environment_overrides_defaults(monkeypatch):
    monkeypatch.setenv("CHROMA_DB_PATH", "/data/chroma")
    monkeypatch.setenv("MAX_UPLOAD_MB", "2")
    s = Settings(_env_file=None)
    assert s.chroma_db_path == "/data/chroma"
    assert s.max_upload_bytes == 2 * 1024 * 1024


def test_env_file_is_read(tmp_path, monkeypatch):
    monkeypatch.delenv("CHROMA_DB_PATH", raising=False)
    env = tmp_path / ".env"
    env.write_text("CHROMA_DB_PATH=from-env-file\nHF_TOKEN=hf_test\n", encoding="utf-8")
    s = Settings(_env_file=env)
    assert s.chroma_db_path == "from-env-file"
    assert s.hf_token == "hf_test"


def test_vector_store_uses_the_configured_path(tmp_path, monkeypatch):
    from src import config
    from src.vector_store import VectorStore

    monkeypatch.setattr(config.get_settings(), "chroma_db_path", str(tmp_path / "db"))
    store = VectorStore()
    assert store.persist_directory == str(tmp_path / "db")
    assert (tmp_path / "db").exists()


def test_retrieval_settings_reach_the_embedder_and_chunker(tmp_path):
    from app import build_services

    settings = Settings(
        _env_file=None,
        chroma_db_path=str(tmp_path),
        hf_token="",
        embedding_batch_size=8,
        embedding_query_prefix="Q: ",
        chunk_size=200,
        chunk_overlap=20,
        chunk_across_pages=True,
    )
    pipeline = build_services(settings).pipeline
    assert (pipeline.embedder.batch_size, pipeline.embedder.query_prefix) == (8, "Q: ")
    chunker = pipeline.chunker
    assert (chunker.chunk_size, chunker.chunk_overlap, chunker.across_pages) == (200, 20, True)
