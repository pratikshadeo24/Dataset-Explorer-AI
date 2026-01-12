import json

from app.core.ingest import read_dataset
from app.core.governance import validate_plan
from app.core.executor import execute_plan
from app.llm.ollama_client import OllamaClient
from app.rag.vector_store import ChromaVectorStore
from app.rag.rag_plan_generator import generate_plan_with_rag


if __name__ == "__main__":
    # Use whichever metadata you want (LLM semantics recommended)
    with open("outputs/metadata_llm.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    df_full, _df_sample, _meta = read_dataset("app/samples/retail.csv", sample_rows=5000)

    client = OllamaClient(model="llama3.1")  # or mistral
    store = ChromaVectorStore(persist_dir="outputs/chroma_db", collection_name="dataset_chunks")

    questions = [
        "Compare revenue by region",
        "Show revenue trend by month",
        "Is there correlation between discount and revenue?",
    ]

    for q in questions:
        print("\n==============================")
        print("QUESTION:", q)

        plan = generate_plan_with_rag(q, metadata, client, store, top_k=6)
        print("PLAN (RAG):", json.dumps(plan.to_dict(), indent=2))

        validate_plan(plan, metadata)
        print("✅ Governance validation passed")

        res = execute_plan(df_full, plan, outputs_dir="outputs")

        if res.table is not None:
            print("\nRESULT TABLE (top 10):")
            print(res.table.head(10).to_string(index=False))

        if res.scalar is not None:
            print("\nRESULT VALUE:")
            print(res.scalar)

        if res.chart_path:
            print("\n📈 Chart saved to:", res.chart_path)
