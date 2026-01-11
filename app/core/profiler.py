from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd


def _safe_float(x):
    try:
        return float(x)
    except Exception:
        return None


def profile_dataframe(df: pd.DataFrame, top_k: int = 5, sample_k: int = 5) -> Dict[str, Any]:
    """
    Profiles a dataframe and returns JSON-serializable dict.
    Uses df provided (we'll pass df_sample from ingestion).
    """
    total_rows = len(df)
    profiles: List[Dict[str, Any]] = []

    for col in df.columns:
        s = df[col]
        null_cnt = int(s.isna().sum())
        null_pct = (null_cnt / total_rows * 100.0) if total_rows else 0.0
        unique_cnt = int(s.nunique(dropna=True))

        dtype = str(s.dtype)

        # sample values (non-null)
        sample_vals = s.dropna().head(sample_k).tolist()
        sample_vals = [str(v) for v in sample_vals]

        col_profile: Dict[str, Any] = {
            "column": str(col),
            "dtype": dtype,
            "row_count": int(total_rows),
            "null_count": null_cnt,
            "null_pct": round(null_pct, 2),
            "unique_count": unique_cnt,
            "sample_values": sample_vals,
        }

        # numeric stats if numeric
        if pd.api.types.is_numeric_dtype(s):
            col_profile.update(
                {
                    "min": _safe_float(s.min(skipna=True)),
                    "max": _safe_float(s.max(skipna=True)),
                    "mean": _safe_float(s.mean(skipna=True)),
                }
            )
        else:
            # top values for non-numeric (categorical-ish)
            vc = s.dropna().astype(str).value_counts().head(top_k)
            col_profile["top_values"] = [{"value": idx, "count": int(cnt)} for idx, cnt in vc.items()]

        profiles.append(col_profile)

    return {
        "dataset": {
            "rows_profiled": int(total_rows),
            "cols_profiled": int(df.shape[1]),
        },
        "columns": profiles,
    }
