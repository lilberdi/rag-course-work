"""RAG-пайплайны: поиск фрагментов и генерация ответа по ним."""
import time
from dataclasses import dataclass

from src.chunking import Chunk, naive_chunks
from src.config import GENERATOR_MODEL, TOP_K
from src.llm import complete
from src.loader import Document, load_documents
from src.retrieval import DenseIndex

# Промпт одинаков для всех пайплайнов: сравнивается только поиск.
SYSTEM_PROMPT = (
    "You answer questions about technical documentation. Use ONLY the provided "
    "context. If the context does not contain the answer, say that the "
    "documentation provided does not cover it. Be concise and precise. "
    "Write the answer in the same language as the question, regardless of any "
    "other consideration: an English question gets an English answer, a Russian "
    "question gets a Russian answer."
)


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n---\n\n".join(
        f"[{i}] source: {chunk.source}\n{chunk.text}" for i, chunk in enumerate(chunks, 1)
    )


@dataclass
class RAGResult:
    answer: str
    chunks: list[Chunk]
    retrieval_latency: float
    generation_latency: float
    prompt_tokens: int
    completion_tokens: int

    @property
    def latency(self) -> float:
        return self.retrieval_latency + self.generation_latency


class RAGPipeline:
    def __init__(self, name: str, chunks: list[Chunk]):
        self.name = name
        self.chunks = chunks
        self.dense = DenseIndex(name, chunks)

    def retrieve(self, question: str, k: int = TOP_K) -> list[Chunk]:
        return self.dense.search(question, k)

    def answer(self, question: str) -> RAGResult:
        started = time.perf_counter()
        chunks = self.retrieve(question)
        retrieval_latency = time.perf_counter() - started
        response = complete(
            GENERATOR_MODEL,
            SYSTEM_PROMPT,
            f"Context:\n{format_context(chunks)}\n\nQuestion: {question}",
        )
        return RAGResult(
            response.text,
            chunks,
            retrieval_latency,
            response.latency,
            response.prompt_tokens,
            response.completion_tokens,
        )


def build_naive(documents: list[Document] | None = None) -> RAGPipeline:
    """Pipeline A: чанкинг по символам + векторный поиск."""
    return RAGPipeline("naive", naive_chunks(documents or load_documents()))
