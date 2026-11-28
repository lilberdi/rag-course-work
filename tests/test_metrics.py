from src.chunking import Chunk
from src.judge import average_precision, supported_share
from src.metrics import retrieval_metrics


def chunk(text, source="a.md"):
    return Chunk(text[:10], source, text)


def test_first_relevant_rank():
    result = retrieval_metrics([chunk("noise"), chunk("The  Quick\nfact")], "a.md", ["quick fact"])
    assert result["hit_rate"] == 1 and result["mrr"] == 0.5


def test_other_source_is_not_relevant():
    assert retrieval_metrics([chunk("fact", "b.md")], "a.md", ["fact"])["hit_rate"] == 0


def test_duplicate_chunks_count_once():
    result = retrieval_metrics([chunk("fact"), chunk("fact")], "a.md", ["fact", "other"])
    assert result["evidence_recall"] == 0.5 and result["ndcg"] < 1


def test_judge_scores():
    assert average_precision([1, 0, 1]) == (1 + 2 / 3) / 2
    assert average_precision([0, 0]) == 0
    assert supported_share([{"supported": 1}, {"supported": 0}]) == 0.5
    assert supported_share([]) is None
