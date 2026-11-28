"""Поиск: векторный (ChromaDB), BM25, объединение RRF и реранкинг."""
import hashlib
import re

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from src.chunking import Chunk
from src.config import EMBEDDING_MODEL, ROOT, RRF_K
from src.models import embed, rerank_scores

BATCH = 128


class DenseIndex:
    def __init__(self, name: str, chunks: list[Chunk]):
        client = chromadb.PersistentClient(
            path=str(ROOT / "chroma_db"), settings=Settings(anonymized_telemetry=False)
        )
        # Хеш корпуса и модели в имени: изменились данные — индекс строится заново.
        digest = hashlib.sha256(EMBEDDING_MODEL.encode())
        for chunk in chunks:
            digest.update(f"{chunk.id}\0{chunk.text}\0".encode())
        self.collection = client.get_or_create_collection(
            f"{name}_{digest.hexdigest()[:16]}", metadata={"hnsw:space": "cosine"}
        )
        self.by_id = {chunk.id: chunk for chunk in chunks}
        if self.collection.count() != len(chunks):
            for start in range(0, len(chunks), BATCH):
                batch = chunks[start : start + BATCH]
                texts = [chunk.text for chunk in batch]
                self.collection.upsert(
                    ids=[chunk.id for chunk in batch],
                    embeddings=embed(texts),
                    documents=texts,
                )

    def search(self, query: str, k: int) -> list[Chunk]:
        result = self.collection.query(query_embeddings=embed([query]), n_results=k)
        return [self.by_id[chunk_id] for chunk_id in result["ids"][0]]


def tokenize(text: str) -> list[str]:
    """Слова в нижнем регистре; идентификаторы сохраняются целиком и по частям.

    "response_model" -> response_model, response, model
    """
    tokens = []
    for word in re.findall(r"\w+", text.lower()):
        tokens.append(word)
        if "_" in word:
            tokens.extend(part for part in word.split("_") if part)
    return tokens


class BM25Index:
    """Лексический поиск: находит точные имена функций и параметров."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(chunk.text) for chunk in chunks])

    def search(self, query: str, k: int) -> list[Chunk]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [self.chunks[i] for i in order if scores[i] > 0]


def reciprocal_rank_fusion(rankings: list[list[Chunk]], k: int = RRF_K) -> list[Chunk]:
    """Объединяет выдачи по рангам: оценки BM25 и косинуса несопоставимы."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, 1):
            chunks[chunk.id] = chunk
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1 / (k + rank)
    return [chunks[i] for i in sorted(scores, key=lambda i: -scores[i])]


def rerank(query: str, chunks: list[Chunk]) -> list[Chunk]:
    scores = rerank_scores(query, [chunk.text for chunk in chunks])
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    return [chunks[i] for i in order]
