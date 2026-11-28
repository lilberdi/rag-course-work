"""Эксперимент: сравнение Naive RAG и Advanced RAG.

    python evaluate.py                  # полный прогон (поиск + генерация + судья)
    python evaluate.py --retrieval-only # только метрики поиска, без LLM

Ответы и оценки кэшируются в results/cache.json: после остановки из-за лимита
Groq повторный запуск продолжает с того же места.
"""
import argparse
import hashlib
import json
import platform
import statistics
import time
from datetime import datetime, timezone

import numpy as np

from src import config
from src.judge import ANSWER_PROMPT, CONTEXT_PROMPT, judge
from src.llm import DailyLimitError
from src.loader import load_documents
from src.metrics import retrieval_metrics
from src.models import device
from src.pipeline import CONFIGS, MAIN, SYSTEM_PROMPT, RAGResult, build, format_context
from src.plots import JUDGE_METRICS, RETRIEVAL_METRICS, plot_ablation, plot_comparison

CACHE_PATH = config.RESULTS_DIR / "cache.json"


def key_of(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:24]


def load_cache() -> dict:
    return json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}


def save_json(path, data) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)  # прерывание не оставит повреждённый файл


def latency_stats(values: list[float]) -> dict:
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p95": float(np.percentile(values, 95)),
    }


def mean_or_none(values: list) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.fmean(present) if present else None


def bootstrap_difference(a: list, b: list, samples: int = 10_000) -> dict | None:
    """Парный bootstrap: 95% доверительный интервал разности B − A."""
    diffs = np.array([y - x for x, y in zip(a, b) if x is not None and y is not None])
    if len(diffs) == 0:
        return None
    rng = np.random.default_rng(config.SEED)
    means = rng.choice(diffs, size=(samples, len(diffs))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean_diff": float(diffs.mean()), "ci95": [float(low), float(high)], "n": len(diffs)}


def evaluate_retrieval(pipelines: dict, questions: list) -> dict:
    results = {}
    for name, pipeline in pipelines.items():
        pipeline.retrieve("warm-up query")  # загрузка моделей не входит в latency
        rows = []
        for item in questions:
            started = time.perf_counter()
            chunks = pipeline.retrieve(item["question"])
            elapsed = time.perf_counter() - started
            rows.append(
                retrieval_metrics(chunks, item["source"], item["evidence"])
                | {"id": item["id"], "latency": elapsed,
                   "context_chars": len(format_context(chunks)),
                   "chunk_ids": [c.id for c in chunks]}
            )
        results[name] = rows
        print(f"[поиск] {name}: " + ", ".join(
            f"{m}={statistics.fmean(r[m] for r in rows):.2f}" for m in RETRIEVAL_METRICS))
    return results


def run_end_to_end(pipelines: dict, questions: list) -> tuple[dict, bool]:
    """Пайплайны чередуются по вопросам, чтобы неполный прогон оставался парным."""
    cache = load_cache()
    rows = {"A": {}, "B": {}}
    try:
        for number, item in enumerate(questions, 1):
            for label, name in MAIN.items():
                pipeline = pipelines[name]
                chunks = pipeline.retrieve(item["question"])
                context = format_context(chunks)

                answer_key = "gen:" + key_of(config.GENERATOR_MODEL, SYSTEM_PROMPT,
                                             item["question"], context)
                if answer_key not in cache:
                    result: RAGResult = pipeline.answer(item["question"])
                    cache[answer_key] = {
                        "answer": result.answer,
                        "retrieval_latency": result.retrieval_latency,
                        "generation_latency": result.generation_latency,
                        "latency": result.latency,
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                    }
                    save_json(CACHE_PATH, cache)
                generated = cache[answer_key]

                judge_key = "judge:" + key_of(config.JUDGE_MODEL, CONTEXT_PROMPT, ANSWER_PROMPT,
                                              item["question"], item["ground_truth"],
                                              generated["answer"], context)
                if judge_key not in cache:
                    cache[judge_key] = judge(item["question"], item["ground_truth"],
                                             generated["answer"], chunks)
                    save_json(CACHE_PATH, cache)

                rows[label][item["id"]] = generated | cache[judge_key]
            print(f"[LLM] вопрос {number}/{len(questions)} готов", flush=True)
    except DailyLimitError as error:
        print(f"\nЛимит Groq исчерпан: {error}\nЗапустите evaluate.py позже: "
              "прогон продолжится с места остановки.")
        return rows, False
    return rows, True


def summarize(retrieval: dict, end_to_end: dict | None, ids: list[int]) -> dict:
    summary = {}
    for label, name in MAIN.items():
        rows = [r for r in retrieval[name] if r["id"] in ids]
        block = {m: statistics.fmean(r[m] for r in rows) for m in RETRIEVAL_METRICS}
        block["context_chars"] = statistics.fmean(r["context_chars"] for r in rows)
        block["retrieval_latency"] = latency_stats([r["latency"] for r in rows])
        if end_to_end:
            answers = [end_to_end[label][i] for i in ids]
            block |= {m: mean_or_none([a[m] for a in answers]) for m in JUDGE_METRICS}
            block["unscored_faithfulness"] = sum(a["faithfulness"] is None for a in answers)
            for part in ("retrieval_latency", "generation_latency", "latency"):
                block[part] = latency_stats([a[part] for a in answers])
            for part in ("prompt_tokens", "completion_tokens"):
                block[part] = statistics.fmean(a[part] for a in answers)
        summary[label] = block
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-only", action="store_true", help="без вызовов LLM")
    parser.add_argument("--limit", type=int, help="только первые N вопросов (отладка)")
    args = parser.parse_args()

    config.RESULTS_DIR.mkdir(exist_ok=True)
    questions = json.loads((config.ROOT / "eval" / "questions.json").read_text())[: args.limit]
    documents = load_documents()
    pipelines = {name: build(name, documents) for name in CONFIGS}

    retrieval = evaluate_retrieval(pipelines, questions)
    ids = [q["id"] for q in questions]
    end_to_end, complete_run = None, True
    if not args.retrieval_only:
        end_to_end, complete_run = run_end_to_end(pipelines, questions)
        # усредняем только вопросы, оценённые обоими пайплайнами
        ids = [i for i in ids if i in end_to_end["A"] and i in end_to_end["B"]]
        if not ids:
            raise SystemExit("Нет ни одного полностью оценённого вопроса.")

    summary = summarize(retrieval, end_to_end, ids)
    ablation = {
        name: {m: statistics.fmean(r[m] for r in rows) for m in RETRIEVAL_METRICS}
        | {"retrieval_latency": latency_stats([r["latency"] for r in rows]),
           "chunks_in_index": len(pipelines[name].chunks)}
        for name, rows in retrieval.items()
    }

    compared = list(RETRIEVAL_METRICS)
    values = {
        label: {r["id"]: r for r in retrieval[name]} for label, name in MAIN.items()
    }
    significance = {
        m: bootstrap_difference([values["A"][i][m] for i in ids], [values["B"][i][m] for i in ids])
        for m in compared
    }
    if end_to_end:
        significance |= {
            m: bootstrap_difference([end_to_end["A"][i][m] for i in ids],
                                    [end_to_end["B"][i][m] for i in ids])
            for m in JUDGE_METRICS
        }

    suffix = "_retrieval" if args.retrieval_only else ""
    save_json(config.RESULTS_DIR / f"metrics{suffix}.json", {
        "meta": {
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "complete": complete_run and not args.limit,
            "n_questions": len(ids),
            "device": device(),
            "platform": platform.platform(),
            "models": {"embedding": config.EMBEDDING_MODEL, "reranker": config.RERANKER_MODEL,
                       "generator": config.GENERATOR_MODEL, "judge": config.JUDGE_MODEL},
            "params": {"chunk_size": config.CHUNK_SIZE, "chunk_overlap": config.CHUNK_OVERLAP,
                       "top_k": config.TOP_K, "candidates": config.CANDIDATES,
                       "rrf_k": config.RRF_K, "seed": config.SEED},
        },
        "pipelines": {label: {"config": name} for label, name in MAIN.items()},
        "summary": summary,
        "ablation_all_questions": ablation,
        "paired_bootstrap_B_minus_A": significance,
    })
    save_json(config.RESULTS_DIR / f"per_question{suffix}.json", {
        "retrieval": retrieval, "end_to_end": end_to_end,
    })
    plot_comparison(summary, len(ids), config.RESULTS_DIR / f"comparison{suffix}.png")
    plot_ablation(ablation, len(questions), config.RESULTS_DIR / "ablation.png")
    print(f"Готово: {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
