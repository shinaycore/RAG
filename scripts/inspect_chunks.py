from src.vector_store import VectorStore
from src.embedding import Embedder

embedder = Embedder()
vs = VectorStore()

q = "The Transformer is a model architecture relying entirely on an attention mechanism"
q_emb = embedder.embed_query(q)
results = vs.search(q_emb, n_results=5, filter_source="self_attention.pdf")

print("Targeted search in self_attention.pdf:")
for r in results:
    print(f"Page {r['page_number']} (Score: {r['score']:.4f}):")
    print(r['text'][:200])
    print("-" * 40)

