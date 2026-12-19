from src.embedding import Embedder
from src.vector_store import VectorStore

embedder = Embedder()
vs = VectorStore()

raw_query = "What is the main architecture proposed in Attention Is All You Need?"
bge_query = f"Represent this sentence for searching relevant passages: {raw_query}"

q_emb = embedder.embed_query(bge_query)
results = vs.search(q_emb, n_results=5)

print("\n--- BGE Instruction Search Results ---")
for r in results:
    print(f"[{r['source']} - Page {r['page_number']}] (Score: {r['score']:.4f})")
    print(r['text'][:200])
    print("-" * 50)

