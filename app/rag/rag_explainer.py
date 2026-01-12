from __future__ import annotations

import json
from typing import Any, Dict, List

import pandas as pd

from app.core.plans import AnalysisPlan
from app.core.executor import ExecResult
from app.llm.ollama_client import OllamaClient
from app.rag.embeddings import embed_texts
from app.rag.vector_store import ChromaVectorStore


def _json_safe(v):
    # minimal safe conversion (timestamps, numpy types handled earlier if needed)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if v is pd.NaT:
        return None
    return v


def _table_preview(df: pd.DataFrame | None, limit: int = 12) -> List[Dict[str, Any]]:
    if df is None or df.empty:
        return []
    rows = df.head(limit).to_dict(orient="records")
    safe_rows = []
    for r in rows:
        safe_rows.append({k: _json_safe(v) for k, v in r.items()})
    return safe_rows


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


def explain_with_rag(
    question: str,
    plan: AnalysisPlan,
    result: ExecResult,
    metadata: Dict[str, Any],
    client: OllamaClient,
    store: ChromaVectorStore,
    top_k: int = 6,
) -> str:
    chunks = retrieve_context_chunks(question, store=store, top_k=top_k)
    retrieved_text = "\n\n".join(
        [f"[{i+1}] id={c['id']} meta={c['meta']}\n{c['text']}" for i, c in enumerate(chunks)]
    )

    system = (
        "You are a data analyst. Explain results clearly for a business user.\n"
        "Rules:\n"
        "- Do NOT invent numbers or columns.\n"
        "- Use ONLY the provided retrieved context + result preview.\n"
        "- Mention assumptions/caveats (missing values, parsing, partial periods).\n"
        "- If correlation is requested, remind that correlation != causation.\n"
        "- Keep it concise and structured.\n"
    )

    payload = {
        "question": question,
        "plan": plan.to_dict(),
        "dataset_summary": metadata.get("dataset_summary", ""),
        "result": {
            "scalar": result.scalar,
            "table_preview": _table_preview(result.table, limit=12),
        },
        "chart_generated": bool(result.chart_path),
    }

    user = (
        "Use the retrieved context (metadata) and the computed result to explain the answer.\n"
        "Output format:\n"
        "1) What I did\n"
        "2) Key result(s)\n"
        "3) Caveats / assumptions\n\n"
        "RETRIEVED CONTEXT:\n"
        f"{retrieved_text}\n\n"
        "COMPUTED RESULT JSON:\n"
        f"{json.dumps(payload, indent=2)}"
    )

    return client.chat(system=system, user=user, temperature=0.2).strip()
