from __future__ import annotations

import re
from typing import Any, Dict, List

DATE_NAME_HINTS = ("date", "dt", "time", "timestamp", "created", "updated")
ID_NAME_HINTS = ("id", "uuid", "guid", "key")
METRIC_NAME_HINTS = ("revenue", "amount", "price", "cost", "sales", "profit", "discount", "rate", "score", "qty", "quantity", "count", "total")

DATE_REGEXES = [
    re.compile(r"^\d{4}-\d{2}-\d{2}$"),      # 2025-01-05
    re.compile(r"^\d{4}/\d{2}/\d{2}$"),      # 2025/01/05
    re.compile(r"^\d{2}/\d{2}/\d{4}$"),      # 01/05/2025
]


def _looks_like_date(values: List[str]) -> bool:
    if not values:
        return False
    hits = 0
    for v in values[:10]:
        s = str(v).strip()
        if any(rx.match(s) for rx in DATE_REGEXES):
            hits += 1
    return hits >= max(1, min(3, len(values) // 2))


def infer_semantic_type(col_name: str, dtype: str, sample_values: List[str]) -> str:
    name = col_name.lower().strip()

    # name-based hints first
    if any(h in name for h in DATE_NAME_HINTS) and _looks_like_date(sample_values):
        return "date"

    if any(name.endswith(h) or f"_{h}" in name for h in ID_NAME_HINTS):
        return "id"

    # value-based date detection (even if name doesn't say date)
    if _looks_like_date(sample_values):
        return "date"

    # dtype-based
    if dtype.startswith("int") or dtype.startswith("float"):
        # if name hints metric -> metric, else metric by default
        if any(h in name for h in METRIC_NAME_HINTS):
            return "metric"
        return "metric"

    if dtype == "bool":
        return "boolean"

    # object/string: decide category vs text
    # crude rule: if low unique relative to sample size => category
    # (we'll compute this in the wrapper where we have unique_count & rows_profiled)
    return "unknown"


def add_semantics(profile_json: Dict[str, Any]) -> Dict[str, Any]:
    """
    Takes the output of profile_dataframe() and adds:
      - semantic_type
      - description (simple generated text)
    """
    rows = profile_json.get("dataset", {}).get("rows_profiled", 0)

    for c in profile_json["columns"]:
        col = c["column"]
        dtype = c["dtype"]
        sample_vals = c.get("sample_values", [])

        sem = infer_semantic_type(col, dtype, sample_vals)

        # refine for string/object columns using uniqueness ratio
        if sem == "unknown":
            unique_cnt = c.get("unique_count", 0)
            # if few uniques compared to rows, it's category
            if rows and unique_cnt <= max(20, int(0.2 * rows)):
                sem = "category"
            else:
                sem = "text"

        c["semantic_type"] = sem
        c["description"] = _default_description(col, sem)

    return profile_json


def _default_description(col: str, sem: str) -> str:
    if sem == "date":
        return f"{col} represents a date/time field."
    if sem == "id":
        return f"{col} is an identifier field."
    if sem == "metric":
        return f"{col} is a numeric metric used for analysis."
    if sem == "category":
        return f"{col} is a categorical dimension for grouping/comparisons."
    if sem == "text":
        return f"{col} contains free-form text."
    if sem == "boolean":
        return f"{col} is a boolean flag."
    return f"{col} is a field in the dataset."
