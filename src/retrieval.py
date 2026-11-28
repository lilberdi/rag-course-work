"""Векторный поиск в ChromaDB."""
import hashlib

import chromadb
from chromadb.config import Settings

from src.chunking import Chunk
from src.config import EMBEDDING_MODEL, ROOT
from src.models import embed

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
