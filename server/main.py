"""FastAPI-бэкенд:  uvicorn server.main:app --port 8000"""
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from typing import Literal

import openai
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src import config
from src.llm import DailyLimitError
from src.models import device
from server.service import RAGService

log = logging.getLogger("rag")

# Примеры берутся из контрольного набора (по id в eval/questions.json).
EXAMPLE_IDS = (1, 8, 13, 20)
PLOTS = {"comparison.png", "comparison_retrieval.png", "ablation.png"}


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    pipeline: Literal["A", "B"]
    retrieval_only: bool = False


def create_app(service: RAGService | None = None) -> FastAPI:
    """В тестах передаётся готовый service, и модели не загружаются."""
    rag = service or RAGService()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if service is None:
            # API отвечает сразу, а интерфейс показывает ход загрузки.
            threading.Thread(target=rag.load, daemon=True).start()
        yield

    app = FastAPI(title="RAG demo", lifespan=lifespan)

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": rag.status,
            "message": rag.message,
            "llm_configured": bool(os.getenv("GROQ_API_KEY")),
            "device": device(),
            "models": {
                "embedding": config.EMBEDDING_MODEL,
                "reranker": config.RERANKER_MODEL,
                "generator": config.GENERATOR_MODEL,
            },
        }

    @app.get("/api/examples")
    def examples() -> list[str]:
        questions = json.loads((config.ROOT / "eval" / "questions.json").read_text("utf-8"))
        by_id = {item["id"]: item["question"] for item in questions}
        return [by_id[i] for i in EXAMPLE_IDS if i in by_id]

    # Обычный def: FastAPI выполняет его в пуле потоков и не блокирует сервер.
    @app.post("/api/ask")
    def ask(request: AskRequest) -> dict:
        if rag.status != "ready":
            raise HTTPException(503, rag.message)
        try:
            return rag.ask(request.pipeline, request.question.strip(), request.retrieval_only)
        except DailyLimitError:
            log.exception("daily limit")
            raise HTTPException(429, "Лимит Groq исчерпан. Включите режим «Только поиск» "
                                     "или повторите позже.") from None
        except openai.AuthenticationError:
            raise HTTPException(502, "Groq отклонил API-ключ. Проверьте .env") from None
        except (openai.APIError, RuntimeError) as error:
            log.exception("llm error")
            raise HTTPException(502, f"Ошибка LLM: {type(error).__name__}") from None

    @app.get("/api/metrics")
    def metrics() -> dict:
        """Итоговые метрики, а если полного прогона ещё нет — только поисковые."""
        for suffix in ("", "_retrieval"):
            path = config.RESULTS_DIR / f"metrics{suffix}.json"
            if not path.exists():
                continue
            plots = {"comparison": f"comparison{suffix}.png", "ablation": "ablation.png"}
            return {
                "file": path.name,
                "retrieval_only": bool(suffix),
                "data": json.loads(path.read_text("utf-8")),
                "plots": {k: f"/api/plots/{v}" for k, v in plots.items()
                          if (config.RESULTS_DIR / v).exists()},
            }
        raise HTTPException(404, "Результатов нет. Запустите python evaluate.py")

    @app.get("/api/plots/{name}")
    def plot(name: str) -> FileResponse:
        path = config.RESULTS_DIR / name
        if name not in PLOTS or not path.exists():
            raise HTTPException(404, "График не найден")
        return FileResponse(path, headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
