import json

from app.llm.ollama_client import OllamaClient
from app.llm.ollama_semantics import infer_column_semantics_with_ollama
from app.core.metadata import build_metadata

if __name__ == "__main__":
    client = OllamaClient(model="llama3.1")  # or mistral

    # Input from Step 2
    in_profile = "outputs/profile.json"
    with open(in_profile, "r", encoding="utf-8") as f:
        prof = json.load(f)

    # Add enriched semantics per column
    for col in prof["columns"]:
        inferred = infer_column_semantics_with_ollama(col, client)
        col.update(inferred)  # adds semantic_type/description/confidence/pii_flag/synonyms/needs_review

    out_profile = "outputs/profile_with_semantics_llm_enriched.json"
    with open(out_profile, "w", encoding="utf-8") as f:
        json.dump(prof, f, indent=2)
    print("✅ Wrote:", out_profile)

    # Deterministic build of governed metadata
    metadata = build_metadata(prof, dataset_name="retail_orders_llm_enriched")

    out_meta = "outputs/metadata_llm_enriched.json"
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print("✅ Wrote:", out_meta)

    print("\n=== ENRICHED METADATA SUMMARY (name | semantic | conf | pii | review | synonyms) ===")
    for c in metadata["columns"]:
        print(
            f"- {c['name']} | {c['semantic_type']} | {c.get('confidence')} | "
            f"pii={c.get('pii_flag')} | review={c.get('needs_review')} | syn={c.get('synonyms')}"
        )
