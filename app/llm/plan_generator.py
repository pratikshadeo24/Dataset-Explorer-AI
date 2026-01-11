from __future__ import annotations

import json
from typing import Any, Dict

from app.core.plans import AnalysisPlan
from app.llm.ollama_client import OllamaClient


def _extract_first_json_object(text: str) -> Dict[str, Any]:
    """
    Ollama sometimes adds extra words. We extract the first {...} block.
    """
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"LLM did not return JSON object. Raw output:\n{text}")

    candidate = text[start : end + 1]
    return json.loads(candidate)


def generate_plan_with_ollama(question: str, metadata: Dict[str, Any], client: OllamaClient) -> AnalysisPlan:
    cols = [c["name"] for c in metadata["columns"]]
    metrics = metadata.get("metrics", [])
    dims = metadata.get("dimensions", [])

    system = (
        "You are a strict JSON generator for an analytics system.\n"
        "Return ONLY valid JSON. No markdown. No explanation. No extra text.\n"
        "You must choose columns ONLY from the provided column list.\n\n"
        "HARD DECISION RULES (must follow):\n"
        "- If the question contains 'trend', 'over time', 'monthly', 'by month', 'by year' -> operation MUST be 'trend_by_time'.\n"
        "- If the question contains 'compare', 'breakdown', 'by region', 'by product', 'by <category>' -> operation MUST be 'groupby_agg'.\n"
        "- If the question contains 'correlation' or 'correlate' -> operation MUST be 'correlation'.\n"
        "- 'trend_by_time' requires time_column to be a date-like column (e.g., contains 'date'/'time') and time_grain.\n"
        "- 'groupby_agg' requires group_by to be a categorical column like region/product.\n\n"
        "Allowed operations:\n"
        "1) trend_by_time: requires y, time_column, time_grain(day|month|year), agg(sum|avg|min|max), chart(line|none)\n"
        "2) groupby_agg: requires group_by, y, agg(sum|avg|min|max), chart(bar|none)\n"
        "3) correlation: requires x, y, chart(scatter|none)\n"
    )

    user = (
        f"DATASET COLUMNS: {cols}\n"
        f"METRICS (preferred y/x): {metrics}\n"
        f"DIMENSIONS (preferred group_by/time_column): {dims}\n\n"
        f"QUESTION: {question}\n\n"
        "Return JSON with these keys exactly:\n"
        "{\n"
        '  "operation": "trend_by_time|groupby_agg|correlation",\n'
        '  "x": null|string,\n'
        '  "y": null|string,\n'
        '  "group_by": null|string,\n'
        '  "time_column": null|string,\n'
        '  "time_grain": null|"day"|"month"|"year",\n'
        '  "agg": null|"sum"|"avg"|"min"|"max",\n'
        '  "chart": "line"|"bar"|"scatter"|"none"\n'
        "}\n"
        "Use null when a field is not required.\n"
    )

    raw = client.chat(system=system, user=user, temperature=0.0)
    plan_dict = _extract_first_json_object(raw)

    # Convert to our dataclass
    return AnalysisPlan(
        operation=plan_dict["operation"],
        x=plan_dict.get("x"),
        y=plan_dict.get("y"),
        group_by=plan_dict.get("group_by"),
        time_column=plan_dict.get("time_column"),
        time_grain=plan_dict.get("time_grain"),
        agg=plan_dict.get("agg"),
        chart=plan_dict.get("chart", "none"),
    )
