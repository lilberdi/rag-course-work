from src.chunking import Chunk
from src.retrieval import BM25Index, reciprocal_rank_fusion, tokenize


def chunk(name, text=""):
    return Chunk(name, "a.md", text or name)


def test_identifiers_are_split_and_kept():
    assert tokenize("Use response_model=X") == ["use", "response_model", "response", "model", "x"]


def test_bm25_finds_exact_identifier():
    chunks = [chunk("1", "about cors"), chunk("2", "set max_age here"), chunk("3", "other text")]
    assert BM25Index(chunks).search("max_age", 1)[0].id == "2"


def test_rrf_prefers_items_found_by_both():
    a, b, c = chunk("a"), chunk("b"), chunk("c")
    assert reciprocal_rank_fusion([[a, b], [c, b]])[0] == b
