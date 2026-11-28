"""LLM-as-a-Judge: четыре метрики в духе RAGAS.

Судья выносит бинарные вердикты по отдельным элементам, а оценку считает код.
Такая оценка стабильнее и объяснимее, чем просьба «поставь балл от 0 до 1».

Context Precision — Average Precision по вердиктам «фрагмент полезен».
Context Recall    — доля утверждений эталона, подтверждаемых контекстом.
Faithfulness      — доля утверждений ответа, подтверждаемых контекстом.
Answer Relevance  — оценка 0..4 соответствия ответа вопросу, делённая на 4.
                    (В RAGAS эта метрика считается через эмбеддинги
                    сгенерированных вопросов; здесь используется упрощение.)
"""
import json

from src.chunking import Chunk
from src.config import JUDGE_MODEL
from src.llm import complete
from src.pipeline import format_context

SYSTEM = (
    "You are a strict, impartial evaluator of a retrieval-augmented QA system. "
    "Judge only from the material given, never from your own knowledge. "
    "Reply with a single JSON object and nothing else."
)

CONTEXT_PROMPT = """Question: {question}

Reference answer: {ground_truth}

Retrieved context chunks:
{context}

Tasks:
1. "chunk_relevant": for EACH of the {n} chunks, in order, 1 if the chunk contains information that helps to produce the reference answer, else 0.
2. "reference_claims": split the reference answer into atomic factual claims. For each give {{"claim": str, "supported": 0 or 1}}, where supported means the claim can be inferred from the retrieved chunks.

JSON schema: {{"chunk_relevant": [0, 1], "reference_claims": [{{"claim": "...", "supported": 1}}]}}"""

ANSWER_PROMPT = """Question: {question}

Context:
{context}

Answer to evaluate: {answer}

Tasks:
1. "answer_claims": split the answer into atomic factual claims. For each give {{"claim": str, "supported": 0 or 1}}, where supported means the claim can be inferred from the context. If the answer only says the information is not available, return an empty list.
2. "relevance": integer 0-4, how directly and completely the answer addresses the question, regardless of factual correctness. 4 = fully addresses it, 2 = partially, 0 = off-topic or a refusal.

JSON schema: {{"answer_claims": [{{"claim": "...", "supported": 1}}], "relevance": 4}}"""


def average_precision(verdicts: list[int]) -> float:
    hits, total = 0, 0.0
    for rank, relevant in enumerate(verdicts, 1):
        if relevant:
            hits += 1
            total += hits / rank
    return total / hits if hits else 0.0


def supported_share(claims: list[dict]) -> float | None:
    if not claims:
        return None
    return sum(bool(claim["supported"]) for claim in claims) / len(claims)


def _ask(prompt: str, validate, attempts: int = 3) -> dict:
    error = None
    for attempt in range(attempts):
        response = complete(JUDGE_MODEL, SYSTEM, prompt, json_mode=True, max_tokens=2000 + 500 * attempt)
        try:
            data = json.loads(response.text)
            validate(data)
            return data
        except (ValueError, KeyError, TypeError, AssertionError) as exc:
            error = exc
    raise RuntimeError(f"Судья трижды вернул некорректный JSON: {error!r}")


def judge(question: str, ground_truth: str, answer: str, chunks: list[Chunk]) -> dict:
    context = format_context(chunks)

    def check_context(data: dict) -> None:
        assert len(data["chunk_relevant"]) == len(chunks)
        assert data["reference_claims"]
        supported_share(data["reference_claims"])

    def check_answer(data: dict) -> None:
        assert 0 <= int(data["relevance"]) <= 4
        supported_share(data["answer_claims"])

    # Два отдельных вызова: эталон не виден при проверке faithfulness.
    retrieved = _ask(
        CONTEXT_PROMPT.format(
            question=question, ground_truth=ground_truth, context=context, n=len(chunks)
        ),
        check_context,
    )
    generated = _ask(
        ANSWER_PROMPT.format(question=question, context=context, answer=answer), check_answer
    )
    return {
        "context_precision": average_precision(retrieved["chunk_relevant"]),
        "context_recall": supported_share(retrieved["reference_claims"]),
        # None (отказ отвечать) не участвует в среднем faithfulness
        "faithfulness": supported_share(generated["answer_claims"]),
        "answer_relevance": int(generated["relevance"]) / 4,
        "verdicts": {**retrieved, **generated},
    }
