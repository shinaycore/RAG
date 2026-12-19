from config.logger import get_logger
from src.embedding import Embedder
from src.vector_store import VectorStore

log = get_logger(__name__)


def test_retrieval():
    embedder = Embedder()
    vector_store = VectorStore()

    query = "What is Retrieval-Augmented Generation?"
    log.info(f"Query: '{query}'")

    query_embedding = embedder.embed_query(query)
    results = vector_store.search(query_embedding=query_embedding, n_results=2)

    log.info(f"Found {len(results)} search results:")
    for idx, r in enumerate(results, 1):
        log.info(f"[{idx}] Score: {r['score']:.4f} | Source: {r['source']} (Page {r['page_number']})")
        log.info(f"    Text: {r['text'][:150]}...")


if __name__ == "__main__":
    test_retrieval()
