"""Загрузка локальных нейросетей (каждая загружается один раз на процесс)."""
from functools import lru_cache

import torch
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=1)
def embedder() -> SentenceTransformer:
    """Bi-encoder: запрос и фрагмент кодируются в векторы независимо."""
    return SentenceTransformer(EMBEDDING_MODEL, device=device())


def embed(texts: list[str]) -> list[list[float]]:
    # normalize_embeddings: косинусная близость = скалярное произведение
    return embedder().encode(
        texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False
    ).tolist()
