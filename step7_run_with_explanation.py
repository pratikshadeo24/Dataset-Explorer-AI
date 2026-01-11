import json

from app.core.ingest import read_dataset
from app.core.intent import build_plan
from app.core.governance import validate_plan
from app.core.executor import execute_plan
from app.core.explainer import explain

if __name__ == "__main__":
    with open("outputs/metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    df_full, _df_sample, _meta = read_dataset("app/samples/retail.csv", sample_rows=5000)

    questions = [
        "Show revenue trend by month",
        "Compare revenue by region",
        "Is there correlation between discount and revenue?",
    ]

    for q in questions:
        print("\n==============================")
        print("QUESTION:", q)

        plan = build_plan(q, metadata)
        validate_plan(plan, metadata)
        res = execute_plan(df_full, plan, outputs_dir="outputs")

        print("\n--- EXPLANATION ---")
        print(explain(plan, res))

        if res.chart_path:
            print("\n📈 Chart saved to:", res.chart_path)
