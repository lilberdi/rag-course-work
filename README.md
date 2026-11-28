# RAG-система для поиска и анализа технической документации

Практическая часть курсовой работы: сравнение Naive RAG и Advanced RAG.

## Структура

- `data/` — корпус документов (`.md`, `.pdf`)
- `src/` — исходный код
- `results/` — метрики (JSON) и графики (PNG)
- `app.py` — демо на Streamlit (пока заглушка)

## Установка

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Корпус

`data/fastapi/` — 20 страниц документации FastAPI из релиза `0.165.0`
(лицензия MIT, см. `data/fastapi/LICENSE`). Примеры кода подставлены из
`docs_src` того же релиза, служебная разметка сайта убрана.

Скачать заново:

```bash
python src/download_docs.py
```

## LLM (Groq)

```bash
cp .env.example .env
```

Затем впишите `GROQ_API_KEY` в `.env`.
