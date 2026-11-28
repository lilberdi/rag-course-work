import math

from src.chunking import Chunk


def _normalize(text: str) -> str:
    return " ".join(text.split()).lower()


def matched_evidence(chunk: Chunk, source: str, evidence: list[str]) -> set[int]:
    if chunk.source != source:
        return set()
    text = _normalize(chunk.text)
    return {i for i, quote in enumerate(evidence) if _normalize(quote) in text}


def retrieval_metrics(chunks: list[Chunk], source: str, evidence: list[str]) -> dict[str, float]:
    found: set[int] = set()
    gains = []
    for chunk in chunks:
        new = matched_evidence(chunk, source, evidence) - found
        found |= new
        gains.append(len(new))

    first = next((rank for rank, gain in enumerate(gains, 1) if gain), None)
    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, 1))
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, len(evidence) + 1))
    return {
        "hit_rate": float(first is not None),
        "mrr": 1 / first if first else 0.0,
        "ndcg": min(dcg / ideal, 1.0),
        "evidence_recall": len(found) / len(evidence),
    }
