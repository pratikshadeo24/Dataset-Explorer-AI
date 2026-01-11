from __future__ import annotations

from typing import Optional
import pandas as pd

from app.core.plans import AnalysisPlan
from app.core.executor import ExecResult


def explain(plan: AnalysisPlan, result: ExecResult, max_items: int = 5) -> str:
    if plan.operation == "trend_by_time":
        return _explain_trend(plan, result)

    if plan.operation == "groupby_agg":
        return _explain_groupby(plan, result, max_items=max_items)

    if plan.operation == "correlation":
        return _explain_correlation(plan, result)

    return "No explanation available for this operation."


def _explain_trend(plan: AnalysisPlan, result: ExecResult) -> str:
    if result.table is None or result.table.empty:
        return (
            f"I attempted to compute a {plan.agg} trend of '{plan.y}' over time, "
            "but there were no valid rows after parsing dates / removing missing values."
        )

    df = result.table
    # df has columns: _time_bucket, y
    first = df.iloc[0]
    last = df.iloc[-1]
    y = plan.y

    direction = "increased" if last[y] > first[y] else "decreased" if last[y] < first[y] else "stayed flat"

    return (
        f"I grouped the data by {plan.time_grain} using '{plan.time_column}' and computed the {plan.agg} of '{y}'.\n"
        f"- The {plan.agg} '{y}' {direction} from {first['_time_bucket'].date()} to {last['_time_bucket'].date()}.\n"
        f"- Earliest bucket value: {first[y]:.2f}\n"
        f"- Latest bucket value: {last[y]:.2f}\n"
        f"Notes:\n"
        f"- Rows with invalid/missing dates or missing '{y}' were excluded.\n"
        f"- If your dataset has partial months, monthly totals may be under-counted."
    )


def _explain_groupby(plan: AnalysisPlan, result: ExecResult, max_items: int = 5) -> str:
    if result.table is None or result.table.empty:
        return (
            f"I attempted to compute '{plan.y}' aggregated by '{plan.group_by}', "
            "but there were no valid rows after removing missing values."
        )

    df = result.table
    y = plan.y
    g = plan.group_by

    top = df.head(max_items)
    lines = [f"I grouped by '{g}' and computed the {plan.agg} of '{y}'."]
    lines.append(f"Top {len(top)} groups by {plan.agg} '{y}':")
    for _, r in top.iterrows():
        lines.append(f"- {r[g]}: {r[y]:.2f}")

    lines.append("Notes:")
    lines.append(f"- Rows with missing '{g}' or '{y}' were excluded.")
    lines.append("- Differences could be influenced by outliers; consider also looking at median or distribution.")

    return "\n".join(lines)


def _explain_correlation(plan: AnalysisPlan, result: ExecResult) -> str:
    if result.scalar is None:
        return "I attempted to compute correlation, but couldn't produce a numeric result."

    corr = result.scalar
    strength = (
        "strong" if abs(corr) >= 0.7 else
        "moderate" if abs(corr) >= 0.4 else
        "weak"
    )
    direction = "positive" if corr > 0 else "negative" if corr < 0 else "no"

    return (
        f"I computed the Pearson correlation between '{plan.x}' and '{plan.y}'.\n"
        f"- Correlation coefficient: {corr:.3f} ({strength}, {direction} relationship)\n"
        f"Notes:\n"
        f"- Only rows where both '{plan.x}' and '{plan.y}' were numeric and non-null were used.\n"
        f"- Correlation does NOT imply causation. A third factor may drive both variables."
    )
