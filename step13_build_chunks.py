import json
from app.rag.chunking import chunk_metadata

if __name__ == "__main__":
    # choose whichever metadata you want to chunk:
    # - outputs/metadata.json (deterministic semantics)
    # - outputs/metadata_llm.json (LLM semantics)
    # - outputs/metadata_llm_enriched.json (LLM enriched)
    in_meta = "outputs/metadata_llm.json"

    with open(in_meta, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    chunks = chunk_metadata(metadata)

    out_path = "outputs/chunks.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)

    print("✅ Wrote:", out_path)
    print("\n=== CHUNK PREVIEW (first 2) ===")
    for ch in chunks[:2]:
        print("\n---")
        print("ID:", ch["id"])
        print("TYPE:", ch["type"])
        print(ch["text"])
