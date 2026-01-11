from __future__ import annotations

import json
from typing import Any, Dict, Optional

import pandas as pd

from app.core.plans import AnalysisPlan
from app.core.executor import ExecResult
from app.llm.ollama_client import OllamaClient
import numpy as np

def _json_safe(v):
    # pandas Timestamp / datetime64
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    # pandas NaT
    if v is pd.NaT:
        return None
    # numpy scalars (int64/float64/bool_)
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        return v.item()
    # numpy NaN
    if isinstance(v, float) and (v != v):  # NaN check
        return None
    return v


def _table_preview(df: pd.DataFrame, limit: int = 15) -> list[dict]:
    """
    Convert first N rows to JSON-friendly preview.
    Converts timestamps + numpy values to JSON-safe types.
    """
    if df is None or df.empty:
        return []

    rows = df.head(limit).to_dict(orient="records")
    safe_rows = []
    for r in rows:
        safe_rows.append({k: _json_safe(v) for k, v in r.items()})
    return safe_rows


def explain_with_ollama(
    question: str,
    plan: AnalysisPlan,
    result: ExecResult,
    metadata: Dict[str, Any],
    client: OllamaClient,
) -> str:
    """
    Ollama generates plain-English explanation only.
    Uses deterministic result + small preview, not raw full data.
    """
    system = (
        "You are a data analyst. Explain results clearly for a business user.\n"
        "Rules:\n"
        "- Do NOT invent numbers. Use only numbers provided.\n"
        "- Mention assumptions/caveats (missing values, parsing, partial periods).\n"
        "- If correlation is requested, remind that correlation != causation.\n"
        "- Keep it concise and structured.\n"
    )

    # Prepare a compact payload
    payload: Dict[str, Any] = {
        "question": question,
        "plan": plan.to_dict(),
        "dataset_summary": metadata.get("dataset_summary", ""),
        "result": {
            "scalar": result.scalar,
            "table_preview": _table_preview(result.table, limit=12) if result.table is not None else [],
        },
        "chart_generated": bool(result.chart_path),
    }

    user = (
        "Explain this analysis result for the user.\n"
        "Output format:\n"
        "1) What I did\n"
        "2) Key result(s)\n"
        "3) Caveats / assumptions\n\n"
        f"INPUT JSON:\n{json.dumps(payload, indent=2)}"
    )

    return client.chat(system=system, user=user, temperature=0.2).strip()
