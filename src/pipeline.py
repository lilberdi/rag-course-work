"""RAG-пайплайны: поиск фрагментов и генерация ответа по ним."""
import time
from dataclasses import dataclass

from src.chunking import Chunk, naive_chunks, structural_chunks
from src.config import CANDIDATES, GENERATOR_MODEL, TOP_K
from src.llm import complete
from src.loader import Document, load_documents
from src.retrieval import BM25Index, DenseIndex, reciprocal_rank_fusion, rerank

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
    def __init__(self, chunks: list[Chunk], index_name: str, hybrid: bool, use_reranker: bool):
        self.chunks = chunks
        self.use_reranker = use_reranker
        self.dense = DenseIndex(index_name, chunks)
        self.bm25 = BM25Index(chunks) if hybrid else None

    def retrieve(self, question: str, k: int = TOP_K) -> list[Chunk]:
        if not self.bm25 and not self.use_reranker:
            return self.dense.search(question, k)
        found = self.dense.search(question, CANDIDATES)
        if self.bm25:
            lexical = self.bm25.search(question, CANDIDATES)
            found = reciprocal_rank_fusion([found, lexical])[:CANDIDATES]
        if self.use_reranker:
            found = rerank(question, found)
        return found[:k]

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


@dataclass(frozen=True)
class PipelineConfig:
    chunker: str  # "naive" | "structural"
    hybrid: bool
    use_reranker: bool


# Порядок задаёт абляцию: каждая конфигурация добавляет один компонент.
CONFIGS = {
    "A: naive": PipelineConfig("naive", hybrid=False, use_reranker=False),
    "+ structural": PipelineConfig("structural", hybrid=False, use_reranker=False),
    "+ hybrid": PipelineConfig("structural", hybrid=True, use_reranker=False),
    "B: + reranker": PipelineConfig("structural", hybrid=True, use_reranker=True),
}
# Два пайплайна, которые сравниваются целиком (с генерацией и судьёй).
MAIN = {"A": "A: naive", "B": "B: + reranker"}

CHUNKERS = {"naive": naive_chunks, "structural": structural_chunks}


def build(name: str, documents: list[Document] | None = None) -> RAGPipeline:
    config = CONFIGS[name]
    chunks = CHUNKERS[config.chunker](documents or load_documents())
    return RAGPipeline(chunks, config.chunker, config.hybrid, config.use_reranker)
