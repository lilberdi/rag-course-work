"""Обёртка над готовыми пайплайнами для веб-интерфейса.

Логика поиска и генерации не меняется: здесь только загрузка моделей и расчёт
скоров найденных фрагментов для отображения (вне замеряемого времени).
"""
import threading
import time

from src.chunking import Chunk
from src.config import EMBEDDING_MODEL, RERANKER_MODEL
from src.loader import load_documents
from src.models import embed, rerank_scores
from src.pipeline import MAIN, RAGPipeline, build

# Какие файлы нужны моделям: без ONNX и прочих лишних гигабайт.
MODEL_FILES = {
    EMBEDDING_MODEL: ["*.json", "*.model", "pytorch_model.bin", "1_Pooling/*"],
    RERANKER_MODEL: ["*.json", "*.model", "model.safetensors"],
}


def download_models() -> None:
    from huggingface_hub import snapshot_download

    for repo, patterns in MODEL_FILES.items():
        try:
            snapshot_download(repo, allow_patterns=patterns, ignore_patterns=["onnx/*"],
                              local_files_only=True)
        except Exception:  # в кэше нет: скачиваем
            snapshot_download(repo, allow_patterns=patterns, ignore_patterns=["onnx/*"])


def chunk_scores(pipeline: RAGPipeline, question: str, chunks: list[Chunk]) -> list[float | None]:
    """Скор, по которому упорядочена выдача пайплайна.

    С реранкером — оценка cross-encoder (0..1), без него — косинусная близость.
    Это разные шкалы, сравнивать их между пайплайнами нельзя.
    """
    if pipeline.use_reranker:
        return rerank_scores(question, [chunk.text for chunk in chunks])
    found = pipeline.dense.collection.query(
        query_embeddings=embed([question]),
        n_results=len(chunks),
        include=["distances"],
    )
    similarity = {i: 1 - d for i, d in zip(found["ids"][0], found["distances"][0])}
    return [similarity.get(chunk.id) for chunk in chunks]


class RAGService:
    def __init__(self) -> None:
        self.pipelines: dict[str, RAGPipeline] = {}
        self.status = "loading"
        self.message = "Загрузка моделей…"
        # Модели общие и не рассчитаны на параллельные вызовы.
        self.lock = threading.Lock()

    def load(self) -> None:
        try:
            self.message = "Скачивание моделей (при первом запуске ~3,4 ГБ)…"
            download_models()
            self.message = "Построение индексов…"
            documents = load_documents()
            for label, name in MAIN.items():
                pipeline = build(name, documents)
                pipeline.retrieve("warm-up")  # первая загрузка моделей в память
                self.pipelines[label] = pipeline
            self.status, self.message = "ready", "Готово"
        except Exception as error:
            self.status, self.message = "error", f"{type(error).__name__}: {error}"
            raise

    def ask(self, label: str, question: str, retrieval_only: bool) -> dict:
        pipeline = self.pipelines[label]
        with self.lock:
            if retrieval_only:
                started = time.perf_counter()
                chunks = pipeline.retrieve(question)
                result = {
                    "answer": None,
                    "retrieval_latency": time.perf_counter() - started,
                    "generation_latency": None,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                }
            else:
                rag = pipeline.answer(question)
                chunks = rag.chunks
                result = {
                    "answer": rag.answer,
                    "retrieval_latency": rag.retrieval_latency,
                    "generation_latency": rag.generation_latency,
                    "prompt_tokens": rag.prompt_tokens,
                    "completion_tokens": rag.completion_tokens,
                }
            scores = chunk_scores(pipeline, question, chunks)
        result["latency"] = result["retrieval_latency"] + (result["generation_latency"] or 0)
        result["pipeline"] = label
        result["score_type"] = "rerank" if pipeline.use_reranker else "cosine"
        result["chunks"] = [
            {"rank": rank, "id": c.id, "source": c.source, "section": c.section,
             "text": c.text, "score": score}
            for rank, (c, score) in enumerate(zip(chunks, scores), 1)
        ]
        return result
