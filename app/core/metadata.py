from __future__ import annotations

from typing import Any, Dict, List


# Governance: what operations are allowed for each semantic type
ALLOWED_OPS = {
    "metric": ["sum", "avg", "min", "max", "trend", "correlation"],
    "category": ["groupby", "topk", "compare"],
    "date": ["trend", "groupby_time"],
    "id": ["count_distinct"],
    "text": ["topk"],          # keep minimal / safe
    "boolean": ["groupby", "compare"],
    "unknown": [],
}

DEFAULT_CONFIDENCE_THRESHOLD = 0.65

def build_metadata(profile_with_semantics: Dict[str, Any], dataset_name: str = "dataset") -> Dict[str, Any]:
    cols: List[Dict[str, Any]] = profile_with_semantics["columns"]

    metrics = [c["column"] for c in cols if c.get("semantic_type") == "metric"]
    dims = [c["column"] for c in cols if c.get("semantic_type") in ("category", "date", "boolean")]
    ids = [c["column"] for c in cols if c.get("semantic_type") == "id"]

    # Simple data quality summary
    high_null = sorted(
        [(c["column"], c.get("null_pct", 0.0)) for c in cols],
        key=lambda x: x[1],
        reverse=True,
    )[:5]

    summary = (
        f"Dataset '{dataset_name}' contains {profile_with_semantics['dataset']['rows_profiled']} rows "
        f"and {profile_with_semantics['dataset']['cols_profiled']} columns. "
        f"Detected {len(metrics)} metrics, {len(dims)} dimensions, and {len(ids)} identifiers."
    )

    metadata_cols: List[Dict[str, Any]] = []
    for c in cols:
        sem = c.get("semantic_type", "unknown")
        conf = float(c.get("confidence", 0.0) or 0.0)
        pii_flag = bool(c.get("pii_flag", False))
        synonyms = c.get("synonyms", []) if isinstance(c.get("synonyms", []), list) else []
        needs_review = bool(c.get("needs_review", False))

        # Deterministic governance rule: low confidence -> unknown + needs_review
        if conf < DEFAULT_CONFIDENCE_THRESHOLD:
            sem = "unknown"
            needs_review = True

        metadata_cols.append(
            {
                "name": c["column"],
                "dtype": c.get("dtype"),
                "semantic_type": sem,
                "description": c.get("description", ""),
                "confidence": round(conf, 3),
                "pii_flag": pii_flag,
                "synonyms": synonyms[:5],
                "needs_review": needs_review,
                "allowed_operations": ALLOWED_OPS.get(sem, []),
            }
        )

    return {
        "dataset_name": dataset_name,
        "dataset_summary": summary,
        "data_quality": {
            "top_null_pct": [{"column": col, "null_pct": pct} for col, pct in high_null],
        },
        "columns": metadata_cols,
        "metrics": metrics,
        "dimensions": dims,
        "identifiers": ids,
    }
