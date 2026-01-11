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

    # Add LLM semantics per column
    for col in prof["columns"]:
        inferred = infer_column_semantics_with_ollama(col, client)
        col["semantic_type"] = inferred["semantic_type"]
        col["description"] = inferred["description"]

    out_profile = "outputs/profile_with_semantics_llm.json"
    with open(out_profile, "w", encoding="utf-8") as f:
        json.dump(prof, f, indent=2)

    print("✅ Wrote:", out_profile)

    # Build metadata using the same Step 4 builder
    metadata = build_metadata(prof, dataset_name="retail_orders_llm")

    out_meta = "outputs/metadata_llm.json"
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("✅ Wrote:", out_meta)

    print("\n=== LLM SEMANTIC TYPES ===")
    for c in prof["columns"]:
        print(f"- {c['column']}: {c['semantic_type']} | {c['description']}")
