import re
import threading
import time

import chromadb

from config.logger import get_logger
from src.config import get_settings
from src.models import Chunk

log = get_logger(__name__)


class VectorStore:
    def __init__(
        self,
        persist_directory: str | None = None,
        collection_name: str = "rag_collection",
        client=None,
    ):
        persist_directory = persist_directory or get_settings().chroma_db_path
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self._client = client or chromadb.PersistentClient(path=persist_directory)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        log.info(f"VectorStore initialized (collection={collection_name}, path={persist_directory})")

    def add_chunks(
        self, chunks: list[Chunk], embeddings: list[list[float]], content_hash: str | None = None
    ) -> None:
        """
        Adds chunks and their embeddings to the vector store. `content_hash`
        (the file's SHA-256) is stored with each chunk to find duplicate files.
        """
        if not chunks:
            log.warning("No chunks to add to vector store")
            return

        log.info(f"Adding {len(chunks)} chunks to vector store")

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        # Chroma metadata cannot hold None, so single-page chunks store page_end = page_number.
        metadatas = [
            {
                "page_number": chunk.page_number,
                "page_end": chunk.page_end or chunk.page_number,
                "source": chunk.source,
                **({"content_hash": content_hash} if content_hash else {}),
            }
            for chunk in chunks
        ]

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

        log.info(f"Vector store now contains {self._collection.count()} total entries")

    def search(
        self,
        query_embedding: list[float],
        n_results: int = 5,
        filter_source: str | None = None,
    ) -> list[dict]:
        """
        Retrieves the top-k most similar chunks to a query embedding,
        returning clean structured records.
        """
        where_filter = {"source": filter_source} if filter_source else None

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
        )

        formatted_results = []
        if results and "ids" in results and results["ids"]:
            ids = results["ids"][0]
            docs = results["documents"][0] if "documents" in results and results["documents"] else []
            metas = results["metadatas"][0] if "metadatas" in results and results["metadatas"] else []
            distances = results["distances"][0] if "distances" in results and results["distances"] else []

            for i, chunk_id in enumerate(ids):
                meta = metas[i] if i < len(metas) else {}
                dist = distances[i] if i < len(distances) else None
                score = 1.0 - dist if dist is not None else None  # Cosine similarity score

                formatted_results.append(
                    {
                        "chunk_id": chunk_id,
                        "text": docs[i] if i < len(docs) else "",
                        "source": meta.get("source", "unknown"),
                        "page_number": meta.get("page_number", 1),
                        "page_end": meta.get("page_end", meta.get("page_number", 1)),
                        "distance": dist,
                        "score": score,
                    }
                )

        return formatted_results

    def has_source(self, source_name: str) -> bool:
        """True if a document with this name is indexed. Reads one row, not the whole collection."""
        return bool(self._collection.get(where={"source": source_name}, limit=1, include=[])["ids"])

    def find_by_hash(self, content_hash: str) -> str | None:
        """Name of an indexed document with this file hash, if there is one."""
        found = self._collection.get(where={"content_hash": content_hash}, limit=1, include=["metadatas"])
        return found["metadatas"][0]["source"] if found["ids"] else None

    def get_indexed_sources(self) -> list[str]:
        """
        Returns a list of unique PDF source filenames currently stored in ChromaDB.
        """
        all_records = self._collection.get(include=["metadatas"])
        metadatas = all_records.get("metadatas", [])
        sources = {meta.get("source") for meta in metadatas if meta and "source" in meta}
        return sorted(list(sources))

    def get_stats(self) -> dict:
        """
        Returns statistics about the vector store collection.
        """
        all_records = self._collection.get(include=["metadatas"])
        metadatas = all_records.get("metadatas", [])

        source_counts: dict[str, int] = {}
        for meta in metadatas:
            if meta and "source" in meta:
                src = meta["source"]
                source_counts[src] = source_counts.get(src, 0) + 1

        return {
            "collection_name": self.collection_name,
            "total_chunks": self._collection.count(),
            "total_documents": len(source_counts),
            "documents": source_counts,
        }

    def delete_source(self, source_name: str) -> int:
        """
        Deletes all chunks associated with a specific PDF source name.
        """
        existing = self._collection.get(where={"source": source_name})
        ids_to_delete = existing.get("ids", [])
        if ids_to_delete:
            self._collection.delete(ids=ids_to_delete)
            log.info(f"Deleted {len(ids_to_delete)} chunks for source: {source_name}")
            return len(ids_to_delete)
        log.warning(f"No chunks found to delete for source: {source_name}")
        return 0

    def clear(self) -> None:
        """
        Deletes all entries in the vector store collection.
        """
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        log.info(f"Cleared all entries from collection: {self.collection_name}")


WORKSPACE_ID_PATTERN = re.compile(r"^[A-Za-z0-9-]{16,64}$")
WORKSPACE_PREFIX = "ws_"


def is_valid_workspace_id(workspace_id: str) -> bool:
    return bool(WORKSPACE_ID_PATTERN.fullmatch(workspace_id or ""))


class WorkspaceStores:
    """
    One Chroma collection per browser workspace, so visitors of the shared
    demo cannot see or delete each other's documents.

    Workspaces unused for `ttl_seconds` are deleted, which bounds disk use.
    """

    def __init__(
        self,
        persist_directory: str | None = None,
        ttl_seconds: float | None = None,
        clock=time.monotonic,
    ):
        settings = get_settings()
        persist_directory = persist_directory or settings.chroma_db_path
        ttl_seconds = ttl_seconds or settings.workspace_ttl_hours * 3600
        self.persist_directory = persist_directory
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._client = chromadb.PersistentClient(path=persist_directory)
        self._last_used: dict[str, float] = {}
        self._lock = threading.Lock()

        # Workspaces left over from a previous run get a full TTL from now.
        now = self._clock()
        for name in self._collection_names():
            self._last_used[name] = now

    @property
    def client(self):
        """The shared Chroma client, for stores outside any workspace (CLI use)."""
        return self._client

    def _collection_names(self) -> list[str]:
        names = []
        for item in self._client.list_collections():
            name = item if isinstance(item, str) else item.name
            if name.startswith(WORKSPACE_PREFIX):
                names.append(name)
        return names

    def get(self, workspace_id: str) -> VectorStore:
        if not is_valid_workspace_id(workspace_id):
            raise ValueError("Invalid workspace id.")
        name = f"{WORKSPACE_PREFIX}{workspace_id}"
        with self._lock:
            self._last_used[name] = self._clock()
        return VectorStore(
            persist_directory=self.persist_directory,
            collection_name=name,
            client=self._client,
        )

    def sweep(self) -> int:
        """Deletes workspaces idle for longer than the TTL. Returns how many."""
        cutoff = self._clock() - self.ttl_seconds
        with self._lock:
            expired = [n for n, t in self._last_used.items() if t < cutoff]
            for name in expired:
                del self._last_used[name]
        for name in expired:
            try:
                self._client.delete_collection(name=name)
            except Exception as exc:  # already gone, or a backend error
                log.warning(f"Could not delete expired workspace {name}: {exc}")
        if expired:
            log.info(f"Deleted {len(expired)} idle workspace(s)")
        return len(expired)
