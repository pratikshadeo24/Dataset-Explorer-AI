import json

from app.core.ingest import read_dataset
from app.core.governance import validate_plan
from app.core.executor import execute_plan

from app.llm.ollama_client import OllamaClient
from app.llm.plan_generator import generate_plan_with_ollama
from app.llm.ollama_explainer import explain_with_ollama


if __name__ == "__main__":
    # ✅ Use LLM-generated metadata
    with open("outputs/metadata_llm.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    df_full, _df_sample, _meta = read_dataset("app/samples/retail.csv", sample_rows=5000)

    client = OllamaClient(model="llama3.1")  # or mistral

    questions = [
        "Show revenue trend by month",
        "Compare revenue by region",
        "Is there correlation between discount and revenue?",
    ]

    for q in questions:
        print("\n==============================")
        print("QUESTION:", q)

        # 1) Plan from Ollama
        plan = generate_plan_with_ollama(q, metadata, client)
        print("PLAN:", json.dumps(plan.to_dict(), indent=2))

        # 2) Governance validation
        validate_plan(plan, metadata)
        print("✅ Governance validation passed")

        # 3) Deterministic execution
        res = execute_plan(df_full, plan, outputs_dir="outputs")

        # 4) Ollama explanation (text only)
        explanation = explain_with_ollama(q, plan, res, metadata, client)
        print("\n--- OLLAMA EXPLANATION ---")
        print(explanation)

        if res.chart_path:
            print("\n📈 Chart saved to:", res.chart_path)
