from src.config import DEFAULT_CHAT_MODEL, Settings


def test_defaults(monkeypatch):
    for name in ("OPENROUTER_MODEL", "CHROMA_DB_PATH", "MAX_UPLOAD_MB"):
        monkeypatch.delenv(name, raising=False)
    s = Settings(_env_file=None)
    assert s.openrouter_model == DEFAULT_CHAT_MODEL
    assert s.chroma_db_path == "data/chroma_db"
    assert s.max_upload_bytes == 10 * 1024 * 1024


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
