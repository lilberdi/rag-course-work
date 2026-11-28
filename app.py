"""Демо для защиты:  streamlit run app.py"""
import json

import pandas as pd
import streamlit as st

from src import config
from src.llm import DailyLimitError
from src.loader import load_documents
from src.pipeline import MAIN, build
from src.plots import JUDGE_METRICS, LABELS, RETRIEVAL_METRICS

st.set_page_config(page_title="RAG по технической документации", layout="wide")


@st.cache_resource(show_spinner="Загружаю модели и строю индексы…")
def load_pipelines():
    documents = load_documents()
    pipelines = {label: build(name, documents) for label, name in MAIN.items()}
    for pipeline in pipelines.values():
        pipeline.retrieve("warm-up")
    return pipelines


def load_questions() -> list[str]:
    path = config.ROOT / "eval" / "questions.json"
    return [item["question"] for item in json.loads(path.read_text())]


def show_sources(chunks) -> None:
    st.caption("Найденные фрагменты")
    for rank, chunk in enumerate(chunks, 1):
        title = f"{rank}. {chunk.source}" + (f" — {chunk.section}" if chunk.section else "")
        with st.expander(title):
            st.code(chunk.text, language=None, wrap_lines=True)


def demo_tab() -> None:
    example = st.selectbox("Пример вопроса", ["Свой вопрос", *load_questions()])
    question = st.text_input(
        "Вопрос (документация на английском, лучше спрашивать по-английски)",
        value="" if example == "Свой вопрос" else example,
    )
    retrieval_only = st.checkbox("Только поиск, без обращения к LLM")
    if not st.button("Спросить", type="primary", disabled=not question.strip()):
        return

    pipelines = load_pipelines()
    for column, (label, pipeline) in zip(st.columns(2), pipelines.items()):
        with column:
            st.subheader(LABELS[label])
            try:
                with st.spinner("Работаю…"):
                    if retrieval_only:
                        show_sources(pipeline.retrieve(question))
                        continue
                    result = pipeline.answer(question)
            except (DailyLimitError, RuntimeError) as error:
                st.error(str(error))
                continue
            total, search, generation = st.columns(3)
            total.metric("Всего, с", f"{result.latency:.2f}")
            search.metric("Поиск, с", f"{result.retrieval_latency:.2f}")
            generation.metric("Генерация, с", f"{result.generation_latency:.2f}")
            st.markdown(result.answer)
            show_sources(result.chunks)


def results_tab() -> None:
    path = config.RESULTS_DIR / "metrics.json"
    if not path.exists():
        path = config.RESULTS_DIR / "metrics_retrieval.json"
    if not path.exists():
        st.info("Результатов пока нет. Запустите: python evaluate.py")
        return

    data = json.loads(path.read_text())
    meta = data["meta"]
    st.caption(f"{path.name} · вопросов: {meta['n_questions']} · {meta['date']}")
    if not meta["complete"]:
        st.warning("Прогон неполный: это промежуточные результаты.")

    names = {**RETRIEVAL_METRICS, **{k: v.replace("\n", " ") for k, v in JUDGE_METRICS.items()}}
    table = pd.DataFrame(
        {
            LABELS[label]: {
                title: block[key] for key, title in names.items() if key in block
            }
            for label, block in data["summary"].items()
        }
    )
    st.dataframe(table.style.format("{:.3f}"))
    suffix = "" if path.name == "metrics.json" else "_retrieval"
    for image in (f"comparison{suffix}.png", "ablation.png"):
        if (config.RESULTS_DIR / image).exists():
            st.image(str(config.RESULTS_DIR / image))


st.title("RAG-поиск по технической документации")
with st.sidebar:
    st.header("Модели")
    st.markdown(
        f"**Bi-encoder:** `{config.EMBEDDING_MODEL}`\n\n"
        f"**Cross-encoder:** `{config.RERANKER_MODEL}`\n\n"
        f"**LLM:** `{config.GENERATOR_MODEL}`"
    )
demo, results = st.tabs(["Демо", "Результаты эксперимента"])
with demo:
    demo_tab()
with results:
    results_tab()
