import json

from app.core.semantics import add_semantics

if __name__ == "__main__":
    in_path = "outputs/profile.json"
    out_path = "outputs/profile_with_semantics.json"

    with open(in_path, "r", encoding="utf-8") as f:
        prof = json.load(f)

    prof2 = add_semantics(prof)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(prof2, f, indent=2)

    print("✅ Wrote:", out_path)

    # Print semantic types summary
    print("\n=== SEMANTIC TYPES ===")
    for c in prof2["columns"]:
        print(f"- {c['column']}: {c['semantic_type']}")
