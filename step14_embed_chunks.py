import json
import numpy as np

from app.rag.embeddings import embed_texts


if __name__ == "__main__":
    in_path = "outputs/chunks.json"
    with open(in_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metas = [c["meta"] for c in chunks]
    types = [c["type"] for c in chunks]

    emb = embed_texts(texts, model_name="all-MiniLM-L6-v2")
    print("\nEmbeddings shape:", emb.shape)

    # Save vectors separately (npz) + index file for mapping
    npz_path = "outputs/chunks_with_embeddings.npz"
    np.savez_compressed(npz_path, embeddings=emb)

    index_path = "outputs/chunks_index.json"
    index = []
    for i in range(len(chunks)):
        index.append({"id": ids[i], "type": types[i], "meta": metas[i]})

    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)

    print("✅ Wrote:", npz_path)
    print("✅ Wrote:", index_path)

    # quick preview
    print("\n=== PREVIEW ===")
    print(index[0])
