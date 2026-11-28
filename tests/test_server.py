from fastapi.testclient import TestClient

from server.main import create_app
from server.service import RAGService
from src.chunking import Chunk
from src.llm import DailyLimitError
from src.pipeline import RAGResult


class FakePipeline:
    use_reranker = True

    def __init__(self, error=None):
        self.error = error

    def retrieve(self, question):
        return [Chunk("a.md#0", "a.md", "text", "Title")]

    def answer(self, question):
        if self.error:
            raise self.error
        return RAGResult("answer", self.retrieve(question), 0.5, 1.0, 10, 5)


def client(monkeypatch, status="ready", error=None):
    monkeypatch.setattr("server.service.rerank_scores", lambda q, texts: [0.9] * len(texts))
    service = RAGService()
    service.status = status
    service.pipelines = {"B": FakePipeline(error)}
    return TestClient(create_app(service))


BODY = {"question": "how?", "pipeline": "B"}


def test_answer_contains_timings_and_scores(monkeypatch):
    data = client(monkeypatch).post("/api/ask", json=BODY).json()
    assert data["latency"] == 1.5 and data["chunks"][0]["score"] == 0.9


def test_retrieval_only_has_no_answer(monkeypatch):
    data = client(monkeypatch).post("/api/ask", json=BODY | {"retrieval_only": True}).json()
    assert data["answer"] is None and data["generation_latency"] is None


def test_errors(monkeypatch):
    assert client(monkeypatch, status="loading").post("/api/ask", json=BODY).status_code == 503
    limited = client(monkeypatch, error=DailyLimitError("org-secret"))
    response = limited.post("/api/ask", json=BODY)
    assert response.status_code == 429 and "org-secret" not in response.text
    assert client(monkeypatch).post("/api/ask", json={"question": "x", "pipeline": "C"}).status_code == 422


def test_metrics_and_plot_whitelist(monkeypatch):
    api = client(monkeypatch)
    assert api.get("/api/metrics").json()["data"]["summary"]["A"]
    assert api.get("/api/plots/cache.json").status_code == 404
    assert len(api.get("/api/examples").json()) == 4
