import json
import numpy as np

from app.rag.vector_store import ChromaVectorStore
from app.rag.embeddings import embed_texts


if __name__ == "__main__":
    # Load chunks + embeddings created in Step 14
    with open("outputs/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)

    idx_path = "outputs/chunks_index.json"
    with open(idx_path, "r", encoding="utf-8") as f:
        index = json.load(f)

    npz = np.load("outputs/chunks_with_embeddings.npz")
    emb = npz["embeddings"]  # shape: (N, D)

    ids = [row["id"] for row in index]
    metadatas = [row["meta"] for row in index]
    documents = [c["text"] for c in chunks]

    # Build/rebuild Chroma collection
    store = ChromaVectorStore(persist_dir="outputs/chroma_db", collection_name="dataset_chunks")
    store.reset()
    store.upsert(
        ids=ids,
        embeddings=emb.tolist(),
        documents=documents,
        metadatas=metadatas,
    )
    print(f"✅ Indexed {len(ids)} chunks into ChromaDB at outputs/chroma_db")

    # ---- Retrieval demo ----
    query = "Compare revenue by region"
    q_emb = embed_texts([query], model_name="all-MiniLM-L6-v2")[0].tolist()

    res = store.query(query_embedding=q_emb, top_k=5)

    print("\nQUERY:", query)
    print("\n=== TOP RESULTS ===")
    for i in range(len(res["ids"][0])):
        doc_id = res["ids"][0][i]
        dist = res["distances"][0][i]
        meta = res["metadatas"][0][i]
        doc = res["documents"][0][i]

        print("\n---")
        print("id:", doc_id)
        print("distance:", dist)
        print("meta:", meta)
        print("text (first 250 chars):", doc[:250].replace("\n", " "))
