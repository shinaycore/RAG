import chromadb

from src.models import Chunk
from config.logger import get_logger

log = get_logger(__name__)


class VectorStore:
    def __init__(
        self,
        persist_directory: str = "data/chroma_db",
        collection_name: str = "rag_collection",
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=persist_directory)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        log.info(
            f"VectorStore initialized (collection={collection_name}, path={persist_directory})"
        )

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """
        Adds chunks and their embeddings to the vector store.
        """
        if not chunks:
            log.warning("No chunks to add to vector store")
            return

        log.info(f"Adding {len(chunks)} chunks to vector store")

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [
            {"page_number": chunk.page_number, "source": chunk.source}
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

                formatted_results.append({
                    "chunk_id": chunk_id,
                    "text": docs[i] if i < len(docs) else "",
                    "source": meta.get("source", "unknown"),
                    "page_number": meta.get("page_number", 1),
                    "distance": dist,
                    "score": score,
                })

        return formatted_results

    def query(self, query_embedding: list[float], n_results: int = 5) -> dict:
        """
        Raw ChromaDB query method for backward compatibility.
        """
        return self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
        )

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