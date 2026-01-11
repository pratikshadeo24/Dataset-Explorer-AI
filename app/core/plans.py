from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Dict, Any


ChartType = Literal["line", "bar", "scatter", "none"]
Operation = Literal["trend_by_time", "groupby_agg", "correlation"]


@dataclass
class AnalysisPlan:
    operation: Operation

    # Common fields
    x: Optional[str] = None
    y: Optional[str] = None

    # For groupby_agg / trend_by_time
    group_by: Optional[str] = None          # e.g., "region" or "order_month"
    time_column: Optional[str] = None       # original date column
    time_grain: Optional[Literal["day", "month", "year"]] = None
    agg: Optional[Literal["sum", "avg", "min", "max"]] = None

    chart: ChartType = "none"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operation": self.operation,
            "x": self.x,
            "y": self.y,
            "group_by": self.group_by,
            "time_column": self.time_column,
            "time_grain": self.time_grain,
            "agg": self.agg,
            "chart": self.chart,
        }
