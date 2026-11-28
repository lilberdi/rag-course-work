import itertools
import json

import pytest

from src import config
from src.chunking import Chunk
from src.loader import load_documents
from src.metrics import matched_evidence
from src.reranker_dataset import (
    DATASET_DIR,
    EXTRA_PAGES,
    NEGATIVES,
    PAGE_COUNTS,
    assign_pages,
    parse_items,
    read_split,
    similar_question,
)

SPLITS = ("train", "val", "test")
built = pytest.mark.skipif(not (DATASET_DIR / "splits.json").exists(), reason="датасет не собран")


def test_page_assignment_is_disjoint_and_reproducible():
    splits = assign_pages()
    assert splits == assign_pages()
    assert {k: len(v) for k, v in splits.items()} == PAGE_COUNTS
    pages = list(itertools.chain.from_iterable(splits.values()))
    assert len(pages) == len(set(pages)) == len(EXTRA_PAGES)


def test_only_verbatim_quotes_are_accepted():
    chunk = Chunk("a.md#0", "a.md", "The response_model argument filters the returned data.")
    items = [
        {"question": "What filters data?", "quote": "response_model argument filters the returned"},
        {"question": "What filters data?", "quote": "an invented quote that is not in the text"},
        {"question": "What does this section say?", "quote": "response_model argument filters the returned"},
    ]
    assert len(parse_items(json.dumps({"items": items}), chunk)) == 1


@built
def test_sources_do_not_leak_between_splits():
    corpus = {d.source for d in load_documents()}
    sources = {}
    for split in SPLITS:
        rows = read_split(split)
        sources[split] = {r["source"] for r in rows} | {n["source"] for r in rows for n in r["negatives"]}
        assert not sources[split] & corpus
    for first, second in itertools.combinations(SPLITS, 2):
        assert not sources[first] & sources[second]


@built
def test_questions_do_not_leak_between_splits():
    manual = json.loads((config.ROOT / "eval" / "questions.json").read_text("utf-8"))
    groups = {split: [r["question"] for r in read_split(split)] for split in SPLITS}
    groups["manual"] = [item["question"] for item in manual]
    for first, second in itertools.combinations(groups, 2):
        assert not any(similar_question(a, b) for a in groups[first] for b in groups[second])


@built
def test_negatives_do_not_contain_the_evidence():
    for split in SPLITS:
        for row in read_split(split):
            assert len(row["negatives"]) == NEGATIVES
            positive = Chunk(row["positive"]["id"], row["source"], row["positive"]["text"])
            assert matched_evidence(positive, row["source"], row["evidence"])
            for negative in row["negatives"]:
                chunk = Chunk(negative["id"], row["source"], negative["text"])
                assert negative["id"] != positive.id
                assert not matched_evidence(chunk, row["source"], row["evidence"])
