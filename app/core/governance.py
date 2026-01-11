from __future__ import annotations

from typing import Dict, Any, Optional

from app.core.plans import AnalysisPlan


def _col_meta(metadata: Dict[str, Any], col_name: Optional[str]) -> Optional[Dict[str, Any]]:
    if not col_name:
        return None
    for c in metadata.get("columns", []):
        if c.get("name") == col_name:
            return c
    return None


def validate_plan(plan: AnalysisPlan, metadata: Dict[str, Any]) -> None:
    """
    Raises ValueError if plan is unsafe or references missing/unsupported columns/ops.
    """
    cols = {c["name"] for c in metadata.get("columns", [])}

    def require_col(name: Optional[str], field: str):
        if not name:
            raise ValueError(f"Plan missing required field: {field}")
        if name not in cols:
            raise ValueError(f"Unknown column in plan ({field}): {name}")

    # Validate by operation type
    if plan.operation == "trend_by_time":
        require_col(plan.y, "y")
        require_col(plan.time_column, "time_column")

        y_meta = _col_meta(metadata, plan.y)
        t_meta = _col_meta(metadata, plan.time_column)

        if not y_meta or "trend" not in y_meta.get("allowed_operations", []):
            raise ValueError(f"Operation 'trend' not allowed for y={plan.y}")

        if not t_meta or "trend" not in t_meta.get("allowed_operations", []):
            raise ValueError(f"Operation 'trend' not allowed for time_column={plan.time_column}")

        if plan.agg not in ("sum", "avg", "min", "max"):
            raise ValueError(f"Invalid agg for trend: {plan.agg}")

        if plan.time_grain not in ("day", "month", "year"):
            raise ValueError(f"Invalid time_grain: {plan.time_grain}")

    elif plan.operation == "groupby_agg":
        require_col(plan.group_by, "group_by")
        require_col(plan.y, "y")

        g_meta = _col_meta(metadata, plan.group_by)
        y_meta = _col_meta(metadata, plan.y)

        if not g_meta or "groupby" not in g_meta.get("allowed_operations", []):
            raise ValueError(f"Operation 'groupby' not allowed for group_by={plan.group_by}")

        if not y_meta or "sum" not in y_meta.get("allowed_operations", []):
            # For simplicity we check sum; you can widen later based on plan.agg
            raise ValueError(f"Aggregation not allowed for y={plan.y}")

        if plan.agg not in ("sum", "avg", "min", "max"):
            raise ValueError(f"Invalid agg for groupby: {plan.agg}")

    elif plan.operation == "correlation":
        require_col(plan.x, "x")
        require_col(plan.y, "y")

        x_meta = _col_meta(metadata, plan.x)
        y_meta = _col_meta(metadata, plan.y)

        if not x_meta or "correlation" not in x_meta.get("allowed_operations", []):
            raise ValueError(f"Correlation not allowed for x={plan.x}")
        if not y_meta or "correlation" not in y_meta.get("allowed_operations", []):
            raise ValueError(f"Correlation not allowed for y={plan.y}")

    else:
        raise ValueError(f"Unsupported operation: {plan.operation}")
