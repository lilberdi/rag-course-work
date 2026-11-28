"""Загрузка локальных нейросетей (каждая загружается один раз на процесс)."""
from functools import lru_cache

import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import EMBEDDING_MODEL, RERANKER_MODEL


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


@lru_cache(maxsize=1)
def reranker() -> CrossEncoder:
    """Cross-encoder: пара (запрос, фрагмент) проходит через трансформер вместе.

    Точнее bi-encoder, но дороже, поэтому применяется только к кандидатам.
    Пара длиннее 512 токенов обрезается.
    """
    return CrossEncoder(RERANKER_MODEL, max_length=512, device=device())


def rerank_scores(query: str, texts: list[str]) -> list[float]:
    return reranker().predict(
        [(query, text) for text in texts], batch_size=16, show_progress_bar=False
    ).tolist()
