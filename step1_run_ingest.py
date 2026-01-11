from app.core.ingest import read_dataset


if __name__ == "__main__":
    df_full, df_sample, meta = read_dataset("app/samples/retail.csv", sample_rows=5)

    print("=== INGESTION METADATA ===")
    print(meta)

    print("\n=== SAMPLE DATA (head) ===")
    print(df_sample)