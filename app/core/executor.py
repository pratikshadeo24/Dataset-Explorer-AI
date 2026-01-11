from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import matplotlib.pyplot as plt

from app.core.plans import AnalysisPlan


@dataclass
class ExecResult:
    table: Optional[pd.DataFrame]
    scalar: Optional[float]
    chart_path: Optional[str]


def _apply_agg(series: pd.Series, agg: str) -> float:
    if agg == "sum":
        return float(series.sum())
    if agg == "avg":
        return float(series.mean())
    if agg == "min":
        return float(series.min())
    if agg == "max":
        return float(series.max())
    raise ValueError(f"Unknown agg: {agg}")


def execute_plan(df: pd.DataFrame, plan: AnalysisPlan, outputs_dir: str = "outputs") -> ExecResult:
    Path(outputs_dir).mkdir(parents=True, exist_ok=True)

    if plan.operation == "trend_by_time":
        if not plan.time_column or not plan.y:
            raise ValueError("trend_by_time requires time_column and y")

        tmp = df.copy()
        tmp[plan.time_column] = pd.to_datetime(tmp[plan.time_column], errors="coerce")

        # Create time bucket column
        if plan.time_grain == "month":
            tmp["_time_bucket"] = tmp[plan.time_column].dt.to_period("M").dt.to_timestamp()
        elif plan.time_grain == "year":
            tmp["_time_bucket"] = tmp[plan.time_column].dt.to_period("Y").dt.to_timestamp()
        else:
            tmp["_time_bucket"] = tmp[plan.time_column].dt.to_period("D").dt.to_timestamp()

        tmp = tmp.dropna(subset=["_time_bucket", plan.y])

        grouped = tmp.groupby("_time_bucket")[plan.y]
        if plan.agg == "sum":
            out = grouped.sum().reset_index(name=plan.y)
        elif plan.agg == "avg":
            out = grouped.mean().reset_index(name=plan.y)
        elif plan.agg == "min":
            out = grouped.min().reset_index(name=plan.y)
        elif plan.agg == "max":
            out = grouped.max().reset_index(name=plan.y)
        else:
            raise ValueError(f"Invalid agg: {plan.agg}")

        chart_path = None
        if plan.chart == "line":
            chart_path = str(Path(outputs_dir) / "trend.png")
            plt.figure()
            plt.plot(out["_time_bucket"], out[plan.y])
            plt.xlabel(plan.time_grain or "time")
            plt.ylabel(plan.y)
            plt.title(f"{plan.y} {plan.agg} trend by {plan.time_grain}")
            plt.xticks(rotation=30, ha="right")
            plt.tight_layout()
            plt.savefig(chart_path, dpi=150)
            plt.close()

        return ExecResult(table=out, scalar=None, chart_path=chart_path)

    if plan.operation == "groupby_agg":
        if not plan.group_by or not plan.y or not plan.agg:
            raise ValueError("groupby_agg requires group_by, y, agg")

        tmp = df.dropna(subset=[plan.group_by, plan.y]).copy()
        grouped = tmp.groupby(plan.group_by)[plan.y]

        if plan.agg == "sum":
            out = grouped.sum().reset_index(name=plan.y)
        elif plan.agg == "avg":
            out = grouped.mean().reset_index(name=plan.y)
        elif plan.agg == "min":
            out = grouped.min().reset_index(name=plan.y)
        elif plan.agg == "max":
            out = grouped.max().reset_index(name=plan.y)
        else:
            raise ValueError(f"Invalid agg: {plan.agg}")

        # Sort descending for readability
        out = out.sort_values(plan.y, ascending=False)

        chart_path = None
        if plan.chart == "bar":
            chart_path = str(Path(outputs_dir) / "groupby.png")
            plt.figure()
            plt.bar(out[plan.group_by].astype(str), out[plan.y])
            plt.xlabel(plan.group_by)
            plt.ylabel(plan.y)
            plt.title(f"{plan.y} {plan.agg} by {plan.group_by}")
            plt.xticks(rotation=30, ha="right")
            plt.tight_layout()
            plt.savefig(chart_path, dpi=150)
            plt.close()

        return ExecResult(table=out, scalar=None, chart_path=chart_path)

    if plan.operation == "correlation":
        if not plan.x or not plan.y:
            raise ValueError("correlation requires x and y")

        tmp = df[[plan.x, plan.y]].dropna().copy()
        tmp[plan.x] = pd.to_numeric(tmp[plan.x], errors="coerce")
        tmp[plan.y] = pd.to_numeric(tmp[plan.y], errors="coerce")
        tmp = tmp.dropna()

        corr = float(tmp[plan.x].corr(tmp[plan.y]))

        chart_path = None
        if plan.chart == "scatter":
            chart_path = str(Path(outputs_dir) / "corr.png")
            plt.figure()
            plt.scatter(tmp[plan.x], tmp[plan.y])
            plt.xlabel(plan.x)
            plt.ylabel(plan.y)
            plt.title(f"Correlation: {corr:.3f}")
            plt.tight_layout()
            plt.savefig(chart_path, dpi=150)
            plt.close()

        return ExecResult(table=None, scalar=corr, chart_path=chart_path)

    raise ValueError(f"Unsupported operation: {plan.operation}")
