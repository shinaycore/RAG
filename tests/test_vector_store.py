"""ChromaDB wrapper and per-workspace collections."""

import pytest

from conftest import WS_A, WS_B, fake_vector
from src.models import Chunk
from src.vector_store import VectorStore, WorkspaceStores, is_valid_workspace_id


def chunk(text, source="a.pdf", page=1):
    return Chunk(text=text, page_number=page, source=source)


@pytest.fixture
def store(tmp_path):
    return VectorStore(persist_directory=str(tmp_path / "db"))


def add(store, chunks):
    store.add_chunks(chunks, [fake_vector(c.text) for c in chunks])


def test_search_ranks_the_most_similar_chunk_first(store):
    add(store, [chunk("cats purr and sleep"), chunk("transformers use attention", page=2)])
    results = store.search(fake_vector("attention in transformers"), n_results=2)
    assert results[0]["text"] == "transformers use attention"
    assert results[0]["page_number"] == 2
    assert results[0]["score"] > results[1]["score"]
    assert results[0]["score"] == pytest.approx(1 - results[0]["distance"])


def test_search_can_filter_by_source(store):
    add(store, [chunk("attention", source="a.pdf"), chunk("attention", source="b.pdf")])
    results = store.search(fake_vector("attention"), n_results=5, filter_source="b.pdf")
    assert [r["source"] for r in results] == ["b.pdf"]


def test_search_on_empty_store_returns_nothing(store):
    assert store.search(fake_vector("anything"), n_results=3) == []


def test_stats_delete_and_clear(store):
    add(store, [chunk("one", "a.pdf"), chunk("two", "a.pdf"), chunk("three", "b.pdf")])
    assert store.get_stats()["documents"] == {"a.pdf": 2, "b.pdf": 1}
    assert store.get_indexed_sources() == ["a.pdf", "b.pdf"]

    assert store.delete_source("a.pdf") == 2
    assert store.delete_source("a.pdf") == 0
    assert store.get_indexed_sources() == ["b.pdf"]

    store.clear()
    assert store.get_stats()["total_chunks"] == 0


def test_adding_no_chunks_is_a_no_op(store):
    store.add_chunks([], [])
    assert store.get_stats()["total_chunks"] == 0


@pytest.mark.parametrize(
    ("workspace_id", "valid"),
    [
        (WS_A, True),
        ("0123456789abcdef", True),
        ("short", False),
        ("x" * 65, False),
        ("../../etc/passwd-xx", False),
        ("has space in it ok?", False),
        ("", False),
    ],
)
def test_workspace_id_validation(workspace_id, valid):
    assert is_valid_workspace_id(workspace_id) is valid


def test_workspaces_are_separate_collections(tmp_path):
    stores = WorkspaceStores(str(tmp_path / "db"))
    add(stores.get(WS_A), [chunk("private to A")])
    assert stores.get(WS_B).get_stats()["total_chunks"] == 0
    with pytest.raises(ValueError):
        stores.get("bad id")


def test_idle_workspaces_are_deleted(tmp_path):
    now = [1000.0]
    stores = WorkspaceStores(str(tmp_path / "db"), ttl_seconds=60, clock=lambda: now[0])
    add(stores.get(WS_A), [chunk("a")])
    now[0] += 30
    add(stores.get(WS_B), [chunk("b")])
    now[0] += 40  # A idle 70 s, B idle 40 s
    assert stores.sweep() == 1
    assert stores.get(WS_A).get_stats()["total_chunks"] == 0  # recreated empty
    assert stores.get(WS_B).get_stats()["total_chunks"] == 1


def test_workspaces_from_a_previous_run_get_a_fresh_ttl(tmp_path):
    path = str(tmp_path / "db")
    add(WorkspaceStores(path).get(WS_A), [chunk("kept")])

    now = [0.0]
    restarted = WorkspaceStores(path, ttl_seconds=60, clock=lambda: now[0])
    now[0] += 30
    assert restarted.sweep() == 0
    now[0] += 40
    assert restarted.sweep() == 1
