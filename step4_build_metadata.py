import json

from app.core.metadata import build_metadata

if __name__ == "__main__":
    in_path = "outputs/profile_with_semantics.json"
    out_path = "outputs/metadata.json"

    with open(in_path, "r", encoding="utf-8") as f:
        prof = json.load(f)

    metadata = build_metadata(prof, dataset_name="retail_orders")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("✅ Wrote:", out_path)

    print("\n=== DATASET SUMMARY ===")
    print(metadata["dataset_summary"])

    print("\n=== COLUMNS (name -> semantic_type -> allowed_operations) ===")
    for c in metadata["columns"]:
        print(f"- {c['name']} -> {c['semantic_type']} -> {c['allowed_operations']}")
