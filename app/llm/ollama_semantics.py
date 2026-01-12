from __future__ import annotations

import json
from typing import Any, Dict, List

from app.llm.ollama_client import OllamaClient


def _extract_first_json_object(text: str) -> Dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"LLM did not return JSON object. Raw output:\n{text}")
    return json.loads(text[start : end + 1])


def infer_column_semantics_with_ollama(
    col_profile: Dict[str, Any],
    client: OllamaClient,
) -> Dict[str, Any]:
    """
    Input: one column profile (from outputs/profile.json)
    Output: {semantic_type, description}
    """
    system = (
        "You are a strict JSON generator for a data dictionary enrichment step.\n"
        "Return ONLY valid JSON. No markdown. No extra text.\n"
        "Pick semantic_type from ONLY: date, id, metric, category, text, boolean, unknown.\n"
        "Set confidence as a number between 0 and 1.\n"
        "pii_flag must be true or false.\n"
        "synonyms must be a list of 0-5 short strings.\n"
        "needs_review must be true if you are not confident.\n"
        "Keep description short (max 20 words).\n"
    )

    # send a compact column context
    payload = {
        "column": col_profile.get("column"),
        "dtype": col_profile.get("dtype"),
        "null_pct": col_profile.get("null_pct"),
        "unique_count": col_profile.get("unique_count"),
        "sample_values": col_profile.get("sample_values", [])[:8],
        # include numeric stats only if present
        "min": col_profile.get("min"),
        "max": col_profile.get("max"),
        "mean": col_profile.get("mean"),
        # include top_values only if present
        "top_values": col_profile.get("top_values", [])[:5],
    }

    user = (
        "Infer column semantics for analytics. Return JSON exactly:\n"
        '{\n'
        '  "semantic_type": "date|id|metric|category|text|boolean|unknown",\n'
        '  "description": "short description",\n'
        '  "confidence": 0.0,\n'
        '  "pii_flag": false,\n'
        '  "synonyms": ["..."],\n'
        '  "needs_review": false\n'
        "}\n\n"
        f"COLUMN PROFILE:\n{json.dumps(payload, indent=2)}\n\n"
        "PII guidance:\n"
        "- Mark pii_flag=true for names, emails, phone numbers, addresses, SSN, DOB.\n"
    )

    raw = client.chat(system=system, user=user, temperature=0.0)
    out = _extract_first_json_object(raw)

    # normalize / guard
    sem = out.get("semantic_type", "unknown")
    if sem not in {"date", "id", "metric", "category", "text", "boolean", "unknown"}:
        sem = "unknown"

    desc = str(out.get("description", "")).strip() or f"{col_profile.get('column')} is a field in the dataset."

    # confidence
    try:
        conf = float(out.get("confidence", 0.0))
    except Exception:
        conf = 0.0
    conf = max(0.0, min(1.0, conf))

    # pii flag
    pii_flag = bool(out.get("pii_flag", False))

    # synonyms
    syn = out.get("synonyms", [])
    if not isinstance(syn, list):
        syn = []
    syn = [str(x).strip() for x in syn if str(x).strip()][:5]

    # needs_review
    needs_review = bool(out.get("needs_review", False))

    return {
        "semantic_type": sem,
        "description": desc,
        "confidence": conf,
        "pii_flag": pii_flag,
        "synonyms": syn,
        "needs_review": needs_review,
    }
