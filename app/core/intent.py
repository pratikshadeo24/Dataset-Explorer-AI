from __future__ import annotations

import re
from typing import Dict, Any, List, Optional

from app.core.plans import AnalysisPlan


def _find_col(cols: List[str], keywords: List[str]) -> Optional[str]:
    """
    Very small helper: find first column whose name contains any keyword.
    """
    cols_l = [c.lower() for c in cols]
    for kw in keywords:
        kw = kw.lower()
        for i, c in enumerate(cols_l):
            if kw in c:
                return cols[i]
    return None


def build_plan(question: str, metadata: Dict[str, Any]) -> AnalysisPlan:
    q = question.lower().strip()
    cols = [c["name"] for c in metadata["columns"]]
    metrics = metadata.get("metrics", [])
    dims = metadata.get("dimensions", [])

    # Heuristics: identify likely metric columns
    revenue_col = _find_col(cols, ["revenue", "sales", "amount"])
    discount_col = _find_col(cols, ["discount"])
    date_col = _find_col(cols, ["date", "dt", "time"])
    region_col = _find_col(cols, ["region", "state", "country"])
    product_col = _find_col(cols, ["product", "item"])

    # 1) Correlation intent
    if "correlation" in q or "correlate" in q:
        # try to pick two metric columns from question keywords
        y1 = discount_col if "discount" in q else None
        y2 = revenue_col if "revenue" in q or "sales" in q else None
        # fallback: first two metrics
        metric_cols = [c for c in metrics if c in cols]
        if y1 is None and metric_cols:
            y1 = metric_cols[0]
        if y2 is None and len(metric_cols) > 1:
            y2 = metric_cols[1]
        return AnalysisPlan(operation="correlation", x=y1, y=y2, chart="scatter")

    # 2) Trend intent (by month)
    if "trend" in q or "over time" in q or ("by month" in q) or ("monthly" in q):
        y = revenue_col or (metrics[0] if metrics else None)
        return AnalysisPlan(
            operation="trend_by_time",
            y=y,
            time_column=date_col,
            time_grain="month",
            agg="sum",
            chart="line",
        )

    # 3) Compare/groupby intent
    if "compare" in q or "by region" in q or "by product" in q or "breakdown" in q:
        y = revenue_col or (metrics[0] if metrics else None)
        if "product" in q:
            group_by = product_col
        else:
            group_by = region_col or (dims[0] if dims else None)
        return AnalysisPlan(
            operation="groupby_agg",
            group_by=group_by,
            y=y,
            agg="sum",
            chart="bar",
        )

    # Default fallback: groupby first dimension with first metric
    y = revenue_col or (metrics[0] if metrics else None)
    group_by = region_col or (dims[0] if dims else None)
    return AnalysisPlan(operation="groupby_agg", group_by=group_by, y=y, agg="sum", chart="bar")
