import json

from app.core.ingest import read_dataset
from app.core.governance import validate_plan
from app.core.executor import execute_plan
from app.llm.ollama_client import OllamaClient
from app.llm.plan_generator import generate_plan_with_ollama


if __name__ == "__main__":
    # Load metadata + full dataset
    with open("outputs/metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    df_full, _df_sample, _meta = read_dataset("app/samples/retail.csv", sample_rows=5000)

    # Configure Ollama client (change model if you pulled a different one)
    client = OllamaClient(model="llama3.1")  # or "mistral"

    questions = [
        "Show revenue trend by month",
        "Compare revenue by region",
        "Is there correlation between discount and revenue?",
    ]

    for q in questions:
        print("\n==============================")
        print("QUESTION:", q)

        plan = generate_plan_with_ollama(q, metadata, client)
        print("PLAN FROM OLLAMA:", json.dumps(plan.to_dict(), indent=2))

        # Governance validation (must pass)
        validate_plan(plan, metadata)
        print("✅ Governance validation passed")

        # Deterministic execution
        res = execute_plan(df_full, plan, outputs_dir="outputs")

        if res.table is not None:
            print("\nRESULT TABLE (top 10):")
            print(res.table.head(10).to_string(index=False))

        if res.scalar is not None:
            print("\nRESULT VALUE:")
            print(res.scalar)

        if res.chart_path:
            print("\n📈 Chart saved to:", res.chart_path)
