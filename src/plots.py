"""Графики результатов (PNG для курсовой)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# Проверенная пара (различима при дальтонизме): A — синий, B — оранжевый.
COLORS = {"A": "#2a78d6", "B": "#eb6834"}
LABELS = {"A": "A: Naive RAG", "B": "B: Advanced RAG"}

JUDGE_METRICS = {
    "context_precision": "Context\nPrecision",
    "context_recall": "Context\nRecall",
    "faithfulness": "Faithfulness",
    "answer_relevance": "Answer\nRelevance",
}
RETRIEVAL_METRICS = {
    "hit_rate": "Hit@5",
    "mrr": "MRR",
    "ndcg": "nDCG@5",
    "evidence_recall": "Evidence Recall",
}


def _style(ax, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=10)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _grouped_bars(ax, categories: list[str], series: dict[str, list[float]], fmt: str) -> None:
    width = 0.38
    for offset, key in zip((-width / 2, width / 2), ("A", "B")):
        positions = [i + offset for i in range(len(categories))]
        bars = ax.bar(
            positions, series[key], width, label=LABELS[key], color=COLORS[key],
            edgecolor=SURFACE, linewidth=2,
        )
        ax.bar_label(bars, fmt=fmt, padding=2, color=INK, fontsize=9)
    ax.set_xticks(range(len(categories)), categories)


def plot_comparison(summary: dict, n_questions: int, path: Path) -> None:
    judged = all("context_precision" in summary[key] for key in ("A", "B"))
    metrics = JUDGE_METRICS if judged else RETRIEVAL_METRICS
    fig, (quality, latency) = plt.subplots(
        1, 2, figsize=(13, 5), width_ratios=(2.2, 1), facecolor=SURFACE
    )

    _style(quality, "Качество (LLM-судья)" if judged else "Качество поиска")
    _grouped_bars(
        quality, list(metrics.values()),
        {key: [summary[key][metric] for metric in metrics] for key in ("A", "B")}, "%.2f",
    )
    quality.set_ylim(0, 1.12)

    _style(latency, "Средняя задержка, с")
    parts = {"retrieval_latency": "Поиск"}
    if judged:
        parts |= {"generation_latency": "Генерация", "latency": "Всего"}
    _grouped_bars(
        latency, list(parts.values()),
        {key: [summary[key][part]["mean"] for part in parts] for key in ("A", "B")}, "%.2f",
    )
    latency.margins(y=0.15)

    handles, labels = quality.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=2, frameon=False, labelcolor=INK)
    fig.text(0.01, 0.01, f"n = {n_questions} вопросов", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_ablation(ablation: dict[str, dict], n_questions: int, path: Path) -> None:
    """Вклад компонентов поиска: по одной панели на метрику, одна серия."""
    fig, axes = plt.subplots(1, len(RETRIEVAL_METRICS), figsize=(14, 4.5), sharey=True,
                             facecolor=SURFACE)
    names = list(ablation)
    for ax, (metric, title) in zip(axes, RETRIEVAL_METRICS.items()):
        _style(ax, title)
        bars = ax.bar(range(len(names)), [ablation[n][metric] for n in names], 0.7,
                      color=COLORS["A"])
        ax.bar_label(bars, fmt="%.2f", padding=2, color=INK, fontsize=9)
        ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=9)
        ax.set_ylim(0, 1.12)
    fig.suptitle(
        f"Абляция поиска: компоненты добавляются по одному (n = {n_questions})",
        x=0.01, ha="left", color=INK,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
