"""Contract tests for the Stage 1 FastAPI bridge. The agent is faked."""

import threading
import time

import pytest
from fastapi.testclient import TestClient

from api.auth import require_kpmg_user
from api.main import app
from api.routes import research as research_route
from src.agent import GenerationError
from src.retrieval import RetrievalError


client = TestClient(app)


@pytest.fixture
def signed_in():
    app.dependency_overrides[require_kpmg_user] = lambda: {"uid": "user-1", "email_verified": True}
    yield
    app.dependency_overrides.pop(require_kpmg_user, None)

PAPER = {"arxiv_id": "2610.13767v1", "title": "DualQuant", "abstract": "We quantize LLMs to 4 bits.",
         "score": 0.8, "rank": 1, "authors": ["A. Author"], "publish_date": "2026-10-15", "categories": ["cs.LG"]}
CHUNK = {"chunk_id": "2610.29544v1_chunk_3", "arxiv_id": "2610.29544v1", "title": "RISK-KV",
         "content": "Selective KV reconstruction.", "breadcrumb": ["3 Method", "3.2 Selection"], "chunk_index": 3,
         "content_type": "text", "score": 0.03, "rank": 1, "authors": ["B. Author", "C. Author"],
         "publish_date": "2026-10-29", "categories": ["cs.CL"]}
STATE = {"query": "q", "paper_hits": [PAPER, {**PAPER, "rank": 2}], "chunk_hits": [CHUNK, {**CHUNK, "rank": 2}],
         "context": "ctx", "answer": "DualQuant reaches 4 bits [DualQuant](https://arxiv.org/abs/2610.13767v1)."}


def fake_agent(monkeypatch, run):
    monkeypatch.setattr(research_route, "run_agent", run)
    # the LLM was given only the top paper and passage
    monkeypatch.setattr(research_route, "hits_in_context", lambda state: (state["paper_hits"][:1], state["chunk_hits"][:1]))


def test_health() -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_research_requires_sign_in() -> None:
    response = client.post("/api/research", json={"query": "What is AI governance?"})

    assert response.status_code == 401
    assert response.json()["detail"] == "Please sign in."


def test_research_returns_the_answer_and_what_the_llm_was_given(monkeypatch, signed_in) -> None:
    calls = []

    def run(query, thread_id=None, *, provider="ollama"):
        calls.append((query, thread_id, provider))
        return STATE

    fake_agent(monkeypatch, run)

    response = client.post(
        "/api/research",
        json={"query": "  How does 4-bit quantization work?  ", "thread_id": "t1", "focus_areas": ["AI Governance"]},
    )

    assert response.status_code == 200
    assert calls == [("How does 4-bit quantization work?", "user-1:t1", "ollama")]
    assert response.json() == {
        "answer": STATE["answer"],
        "suggested_query": "",
        "papers": [{"arxiv_id": "2610.13767v1", "title": "DualQuant", "abstract": "We quantize LLMs to 4 bits.",
                    "url": "https://arxiv.org/abs/2610.13767v1", "rank": 1, "authors": ["A. Author"],
                    "publish_date": "2026-10-15", "categories": ["cs.LG"]}],
        "retrieved_chunks": [{"paper_id": "2610.29544v1", "title": "RISK-KV", "section_title": "3 Method > 3.2 Selection",
                              "chunk_text": "Selective KV reconstruction.", "chunk_index": 3, "score": 0.03,
                              "rank": 1, "url": "https://arxiv.org/abs/2610.29544v1", "authors": ["B. Author", "C. Author"],
                              "publish_date": "2026-10-29", "categories": ["cs.CL"]}],
    }


def test_research_returns_a_suggested_query(monkeypatch, signed_in) -> None:
    def run(query, thread_id=None, *, provider="ollama"):
        return {**STATE, "suggested_query": "What causes hallucination in large language models?"}

    fake_agent(monkeypatch, run)

    response = client.post("/api/research", json={"query": "AI stuff"})

    assert response.status_code == 200
    assert response.json()["suggested_query"] == "What causes hallucination in large language models?"


def test_research_rejects_blank_query(signed_in) -> None:
    response = client.post("/api/research", json={"query": "   "})

    assert response.status_code == 422


def test_research_honors_selected_provider(monkeypatch, signed_in) -> None:
    providers = []

    def run(query, thread_id=None, *, provider):
        providers.append(provider)
        return STATE

    fake_agent(monkeypatch, run)
    assert client.post("/api/research", json={"query": "AI governance?", "provider": "gemini"}).status_code == 200
    assert client.post("/api/research", json={"query": "AI governance?", "provider": "anthropic"}).status_code == 422
    assert client.post("/api/research", json={"query": "AI governance?", "provider": "openai"}).status_code == 200
    assert providers == ["gemini", "openai"]


def test_search_failure_is_a_503(monkeypatch, signed_in) -> None:
    def fail(_query, thread_id=None, *, provider="ollama"):
        raise RetrievalError("Couldn't reach Qdrant")

    fake_agent(monkeypatch, fail)

    response = client.post("/api/research", json={"query": "What is AI governance?"})

    assert response.status_code == 503
    assert "paper search failed" in response.json()["detail"]


def test_llm_failure_is_a_502(monkeypatch, signed_in) -> None:
    def fail(_query, thread_id=None, *, provider="ollama"):
        raise GenerationError("connection refused")

    fake_agent(monkeypatch, fail)

    response = client.post("/api/research", json={"query": "What is AI governance?"})

    assert response.status_code == 502
    assert "Ollama" in response.json()["detail"]


def test_questions_are_answered_one_at_a_time(monkeypatch) -> None:
    from src import agent

    running, overlaps = [], []

    def slow_agent(query, thread_id=None, *, provider="ollama"):
        running.append(query)
        overlaps.append(len(running))
        time.sleep(0.05)
        running.remove(query)
        return STATE

    monkeypatch.setattr(agent, "run_agent", slow_agent)
    threads = [threading.Thread(target=research_route.run_agent, args=(f"q{i}",)) for i in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert overlaps == [1, 1, 1]
