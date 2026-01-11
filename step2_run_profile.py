import json

from app.core.ingest import read_dataset
from app.core.profiler import profile_dataframe

if __name__ == "__main__":
    # Use sample rows for profiling (enterprise-style)
    _df_full, df_sample, meta = read_dataset("app/samples/retail.csv", sample_rows=5000)

    prof = profile_dataframe(df_sample, top_k=5, sample_k=5)

    out_path = "outputs/profile.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(prof, f, indent=2)

    print("=== INGEST META ===")
    print(meta)

    print("\n✅ Profile written to:", out_path)

    # Print a quick preview for 2 columns only (so output stays readable)
    print("\n=== PREVIEW (first 2 columns) ===")
    print(json.dumps({"columns": prof["columns"][:2]}, indent=2))
