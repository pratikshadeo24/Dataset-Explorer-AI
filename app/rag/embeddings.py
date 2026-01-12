from __future__ import annotations

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer


def embed_texts(texts: List[str], model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """
    Returns embeddings matrix of shape (n, d)
    """
    model = SentenceTransformer(model_name)
    emb = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,  # cosine similarity works well with normalized vectors
    )
    return np.asarray(emb, dtype=np.float32)
