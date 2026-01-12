from __future__ import annotations

import json
from typing import Any, Dict, List

from app.core.plans import AnalysisPlan
from app.llm.ollama_client import OllamaClient
from app.rag.embeddings import embed_texts
from app.rag.vector_store import ChromaVectorStore


def _extract_first_json_object(text: str) -> Dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"LLM did not return JSON object. Raw output:\n{text}")
    return json.loads(text[start : end + 1])


def retrieve_context_chunks(
    question: str,
    store: ChromaVectorStore,
    top_k: int = 6,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> List[Dict[str, Any]]:
    q_emb = embed_texts([question], model_name=embedding_model)[0].tolist()
    res = store.query(query_embedding=q_emb, top_k=top_k)

    chunks = []
    for i in range(len(res["ids"][0])):
        chunks.append(
            {
                "id": res["ids"][0][i],
                "distance": res["distances"][0][i],
                "meta": res["metadatas"][0][i],
                "text": res["documents"][0][i],
            }
        )
    return chunks


def generate_plan_with_rag(
    question: str,
    metadata: Dict[str, Any],
    client: OllamaClient,
    store: ChromaVectorStore,
    top_k: int = 6,
) -> AnalysisPlan:
    cols = [c["name"] for c in metadata["columns"]]
    metrics = metadata.get("metrics", [])
    dims = metadata.get("dimensions", [])

    chunks = retrieve_context_chunks(question, store=store, top_k=top_k)

    system = (
        "You are a strict JSON generator for an analytics system.\n"
        "Return ONLY valid JSON. No markdown. No extra text.\n"
        "You must choose columns ONLY from the provided column list.\n\n"
        "HARD DECISION RULES (must follow):\n"
        "- If the question contains 'trend', 'over time', 'monthly', 'by month', 'by year' -> operation MUST be 'trend_by_time'.\n"
        "- If the question contains 'compare', 'breakdown', 'by region', 'by product', 'by <category>' -> operation MUST be 'groupby_agg'.\n"
        "- If the question contains 'correlation' or 'correlate' -> operation MUST be 'correlation'.\n\n"
        "Allowed operations:\n"
        "1) trend_by_time: requires y, time_column, time_grain(day|month|year), agg(sum|avg|min|max), chart(line|none)\n"
        "2) groupby_agg: requires group_by, y, agg(sum|avg|min|max), chart(bar|none)\n"
        "3) correlation: requires x, y, chart(scatter|none)\n"
    )

    # Only pass retrieved context to reduce noise + hallucination
    retrieved_text = "\n\n".join(
        [f"[{i+1}] id={c['id']} meta={c['meta']}\n{c['text']}" for i, c in enumerate(chunks)]
    )

    user = (
        f"DATASET COLUMNS: {cols}\n"
        f"METRICS (preferred y/x): {metrics}\n"
        f"DIMENSIONS (preferred group_by/time_column): {dims}\n\n"
        "RETRIEVED CONTEXT (most relevant metadata chunks):\n"
        f"{retrieved_text}\n\n"
        f"QUESTION: {question}\n\n"
        "Return JSON with these keys exactly:\n"
        "{\n"
        '  "operation": "trend_by_time|groupby_agg|correlation",\n'
        '  "x": null|string,\n'
        '  "y": null|string,\n'
        '  "group_by": null|string,\n'
        '  "time_column": null|string,\n'
        '  "time_grain": null|"day"|"month"|"year",\n'
        '  "agg": null|"sum"|"avg"|"min"|"max",\n'
        '  "chart": "line"|"bar"|"scatter"|"none"\n'
        "}\n"
        "Use null when a field is not required.\n"
    )

    raw = client.chat(system=system, user=user, temperature=0.0)
    d = _extract_first_json_object(raw)

    return AnalysisPlan(
        operation=d["operation"],
        x=d.get("x"),
        y=d.get("y"),
        group_by=d.get("group_by"),
        time_column=d.get("time_column"),
        time_grain=d.get("time_grain"),
        agg=d.get("agg"),
        chart=d.get("chart", "none"),
    )
