import argparse
import json
import random
import re

import numpy as np

from src import config
from src.chunking import Chunk, structural_chunks
from src.download_docs import TAG, clean, fetch
from src.llm import DailyLimitError, complete
from src.loader import load_documents
from src.metrics import matched_evidence
from src.retrieval import BM25Index, reciprocal_rank_fusion, tokenize

FINETUNE_DIR = config.ROOT / "finetune"
PAGES_DIR = FINETUNE_DIR / "pages"
DATASET_DIR = FINETUNE_DIR / "dataset"
CACHE_PATH = FINETUNE_DIR / "generation_cache.json"

PAGE_COUNTS = {"test": 10, "val": 10, "train": 36}
CHUNKS_PER_PAGE = {"train": 4, "val": 4, "test": 5}
QUESTIONS_PER_CHUNK = 2
NEGATIVES = 7
MIN_CHUNK_CHARS = 300
MAX_SHINGLE_OVERLAP = 0.5
MAX_QUESTION_SIMILARITY = 0.7
SPLIT_ORDER = ("test", "val", "train")

EXTRA_PAGES = """
advanced/additional-responses advanced/advanced-dependencies advanced/async-tests
advanced/behind-a-proxy advanced/custom-response advanced/dataclasses
advanced/generate-clients advanced/middleware advanced/openapi-callbacks
advanced/openapi-webhooks advanced/opentelemetry advanced/path-operation-advanced-configuration
advanced/request-body-limits advanced/response-directly advanced/security/http-basic-auth
advanced/security/oauth2-scopes advanced/settings advanced/stream-data
advanced/strict-content-type advanced/sub-applications advanced/templates advanced/websockets
deployment/concepts deployment/https deployment/manually deployment/server-workers
deployment/versions how-to/configure-swagger-ui how-to/custom-docs-ui-assets
how-to/custom-request-and-route how-to/extending-openapi how-to/graphql
how-to/migrate-from-pydantic-v1-to-pydantic-v2 how-to/separate-openapi-schemas
tutorial/body-multiple-params tutorial/body-nested-models tutorial/body-updates
tutorial/cookie-param-models tutorial/dependencies/classes-as-dependencies
tutorial/dependencies/dependencies-in-path-operation-decorators
tutorial/dependencies/sub-dependencies tutorial/extra-data-types tutorial/extra-models
tutorial/header-param-models tutorial/header-params tutorial/metadata
tutorial/path-operation-configuration tutorial/path-params-numeric-validations
tutorial/query-param-models tutorial/request-files tutorial/request-form-models
tutorial/request-forms tutorial/response-status-code tutorial/schema-extra-example
tutorial/security/get-current-user tutorial/security/simple-oauth2
""".split()

SYSTEM = "You write search queries for a technical documentation retrieval dataset. Reply with JSON only."

PROMPT = """Documentation fragment from the page "{source}":

{text}

Write {count} different questions that a developer might type into a search box and that this fragment answers.

Rules:
- Each question must be understandable on its own. Never refer to "this fragment", "this example", "the code above" or "this section".
- Mention the feature or technology the question is about.
- Prefer your own wording over copying sentences from the fragment.
- For each question copy one "quote": a single contiguous piece of 30 to 200 characters, character for character, from the fragment's prose or code, that contains the answer.

JSON schema: {{"items": [{{"question": "...", "quote": "..."}}]}}"""


def page_name(page: str) -> str:
    return page.replace("/", "__") + ".md"


def assign_pages() -> dict[str, list[str]]:
    pages = sorted(EXTRA_PAGES)
    random.Random(config.SEED).shuffle(pages)
    splits, start = {}, 0
    for split, count in PAGE_COUNTS.items():
        splits[split] = sorted(pages[start : start + count])
        start += count
    return splits


def download_pages(splits: dict[str, list[str]]) -> None:
    for split, pages in splits.items():
        folder = PAGES_DIR / split
        folder.mkdir(parents=True, exist_ok=True)
        for page in pages:
            path = folder / page_name(page)
            if not path.exists():
                path.write_text(clean(fetch(f"docs/en/docs/{page}.md")), encoding="utf-8")


def shingles(text: str, size: int = 8) -> set[tuple[str, ...]]:
    words = tokenize(re.sub(r"^\[[^\n]*\]\n", "", text))
    return {tuple(words[i : i + size]) for i in range(max(len(words) - size + 1, 1))}


def overlap(candidate: set, reference: set) -> float:
    return len(candidate & reference) / len(candidate) if candidate else 0.0


def split_pools() -> tuple[dict[str, list[Chunk]], dict[str, int]]:
    seen: set = set()
    for chunk in structural_chunks(load_documents()):
        seen |= shingles(chunk.text)
    pools, dropped = {}, {}
    for split in SPLIT_ORDER:
        chunks = structural_chunks(load_documents(PAGES_DIR / split))
        kept = [c for c in chunks if overlap(shingles(c.text), seen) <= MAX_SHINGLE_OVERLAP]
        pools[split], dropped[split] = kept, len(chunks) - len(kept)
        for chunk in kept:
            seen |= shingles(chunk.text)
    return pools, dropped


def sample_chunks(pool: list[Chunk], per_page: int) -> list[Chunk]:
    rng = random.Random(config.SEED)
    selected = []
    for source in sorted({c.source for c in pool}):
        suitable = [c for c in pool if c.source == source and len(c.text) >= MIN_CHUNK_CHARS]
        selected.extend(rng.sample(suitable, min(per_page, len(suitable))))
    return selected


def similar_question(a: str, b: str) -> bool:
    first, second = set(tokenize(a)), set(tokenize(b))
    return len(first & second) / len(first | second) > MAX_QUESTION_SIMILARITY


def parse_items(text: str, chunk: Chunk) -> list[dict]:
    items = []
    for item in json.loads(text)["items"]:
        question, quote = str(item["question"]).strip(), str(item["quote"]).strip()
        vague = re.search(r"\b(this|the) (fragment|snippet|section|passage|example above)\b|\babove\b",
                          question, re.IGNORECASE)
        if not vague and 30 <= len(quote) <= 250 and matched_evidence(chunk, chunk.source, [quote]):
            items.append({"question": question, "quote": quote})
    return items


def generate_questions(chunk: Chunk, cache: dict) -> list[dict]:
    key = f"{config.GENERATOR_MODEL}|{chunk.id}|{chunk.text}"
    if key not in cache:
        prompt = PROMPT.format(source=chunk.source, text=chunk.text, count=QUESTIONS_PER_CHUNK)
        for _ in range(3):
            response = complete(config.GENERATOR_MODEL, SYSTEM, prompt, json_mode=True, max_tokens=900)
            try:
                cache[key] = parse_items(response.text, chunk)
                break
            except (ValueError, KeyError, TypeError):
                continue
        else:
            cache[key] = []
        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache[key]


class NegativeMiner:
    def __init__(self, pool: list[Chunk]):
        from src.models import embed

        self.embed = embed
        self.pool = pool
        self.vectors = np.array(embed([c.text for c in pool]))
        self.bm25 = BM25Index(pool)

    def candidates(self, question: str, k: int) -> list[Chunk]:
        scores = self.vectors @ np.array(self.embed([question])[0])
        dense = [self.pool[i] for i in np.argsort(-scores, kind="stable")[:k]]
        return reciprocal_rank_fusion([dense, self.bm25.search(question, k)])[:k]

    def negatives(self, question: str, positive: Chunk, quote: str) -> list[Chunk]:
        positive_shingles = shingles(positive.text)
        found = [
            c for c in self.candidates(question, config.CANDIDATES)
            if c.id != positive.id
            and not matched_evidence(c, c.source, [quote])
            and overlap(shingles(c.text), positive_shingles) <= MAX_SHINGLE_OVERLAP
        ]
        return found[:NEGATIVES]


def read_split(split: str) -> list[dict]:
    path = DATASET_DIR / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def build() -> None:
    splits = assign_pages()
    download_pages(splits)
    pools, dropped = split_pools()
    cache = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}
    manual = json.loads((config.ROOT / "eval" / "questions.json").read_text("utf-8"))
    accepted = [item["question"] for item in manual]
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    stats = {}

    for split in SPLIT_ORDER:
        chunks = sample_chunks(pools[split], CHUNKS_PER_PAGE[split])
        miner = NegativeMiner(pools[split])
        rows, rejected = [], 0
        for number, chunk in enumerate(chunks, 1):
            for item in generate_questions(chunk, cache):
                if any(similar_question(item["question"], other) for other in accepted):
                    rejected += 1
                    continue
                negatives = miner.negatives(item["question"], chunk, item["quote"])
                if len(negatives) < NEGATIVES:
                    rejected += 1
                    continue
                accepted.append(item["question"])
                rows.append({
                    "id": f"{split}-{len(rows) + 1}",
                    "question": item["question"],
                    "source": chunk.source,
                    "evidence": [item["quote"]],
                    "positive": {"id": chunk.id, "text": chunk.text},
                    "negatives": [{"id": c.id, "source": c.source, "text": c.text} for c in negatives],
                })
            if number % 10 == 0 or number == len(chunks):
                print(f"{split}: {number}/{len(chunks)} фрагментов, {len(rows)} вопросов", flush=True)
        (DATASET_DIR / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        stats[split] = {
            "pages": [page_name(p) for p in splits[split]],
            "pool_chunks": len(pools[split]),
            "dropped_near_duplicate_chunks": dropped[split],
            "sampled_chunks": len(chunks),
            "questions": len(rows),
            "rejected_questions": rejected,
        }

    (DATASET_DIR / "splits.json").write_text(json.dumps({
        "fastapi_tag": TAG, "seed": config.SEED, "generator": config.GENERATOR_MODEL,
        "negatives_per_question": NEGATIVES, "max_shingle_overlap": MAX_SHINGLE_OVERLAP,
        "max_question_similarity": MAX_QUESTION_SIMILARITY,
        "test_manual": {"questions_file": "eval/questions.json", "corpus": "data/"},
        "splits": stats,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    argparse.ArgumentParser(description="Сборка датасета для дообучения реранкера").parse_args()
    try:
        build()
    except DailyLimitError as error:
        raise SystemExit(f"Лимит Groq исчерпан: {error}\nПовторный запуск продолжит с кэша.") from None
