from __future__ import annotations

from typing import Any, Dict, List


def chunk_metadata(metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Turns metadata into retrievable text chunks.
    Output chunks are what we'll embed + store in vector DB.
    Each chunk:
      - id: stable identifier
      - type: dataset_summary | column
      - text: the retrievable text
      - meta: structured fields for filtering
    """
    chunks: List[Dict[str, Any]] = []

    dataset_name = metadata.get("dataset_name", "dataset")
    dataset_summary = metadata.get("dataset_summary", "")

    # 1) Dataset-level chunk
    chunks.append(
        {
            "id": f"{dataset_name}::dataset_summary",
            "type": "dataset_summary",
            "text": f"Dataset: {dataset_name}\nSummary: {dataset_summary}\n"
                    f"Metrics: {metadata.get('metrics', [])}\n"
                    f"Dimensions: {metadata.get('dimensions', [])}\n"
                    f"Identifiers: {metadata.get('identifiers', [])}\n",
            "meta": {
                "dataset_name": dataset_name,
            },
        }
    )

    # 2) Column-level chunks
    for c in metadata.get("columns", []):
        col_name = c.get("name")
        sem = c.get("semantic_type")
        dtype = c.get("dtype")
        desc = c.get("description", "")
        allowed_ops = c.get("allowed_operations", [])

        synonyms = c.get("synonyms", [])  # only present in enriched metadata
        pii_flag = c.get("pii_flag", False)
        confidence = c.get("confidence", None)

        text_parts = [
            f"Dataset: {dataset_name}",
            f"Column: {col_name}",
            f"Semantic type: {sem}",
            f"Data type: {dtype}",
            f"Description: {desc}",
            f"Allowed operations: {allowed_ops}",
        ]
        if synonyms:
            text_parts.append(f"Synonyms: {synonyms}")
        if confidence is not None:
            text_parts.append(f"Confidence: {confidence}")
        text_parts.append(f"PII: {pii_flag}")

        chunks.append(
            {
                "id": f"{dataset_name}::col::{col_name}",
                "type": "column",
                "text": "\n".join(text_parts),
                "meta": {
                    "dataset_name": dataset_name,
                    "column": col_name,
                    "semantic_type": sem,
                    "dtype": dtype,
                    "pii_flag": pii_flag,
                },
            }
        )

    return chunks
