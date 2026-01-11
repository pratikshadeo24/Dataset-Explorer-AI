import json

from app.core.intent import build_plan

if __name__ == "__main__":
    meta_path = "outputs/metadata.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    questions = [
        "Show revenue trend by month",
        "Compare revenue by region",
        "Is there correlation between discount and revenue?",
    ]

    for q in questions:
        plan = build_plan(q, metadata)
        print("\nQUESTION:", q)
        print("PLAN:", json.dumps(plan.to_dict(), indent=2))
