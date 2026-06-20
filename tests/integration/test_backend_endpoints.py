"""HTTP surface via FastAPI TestClient (agents + vector search mocked)."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from tests.integration.test_debate_flow import (
    _FakeAdjudicator,
    _FakeOpponent,
    _FakeProponent,
)


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(autouse=True)
def reset_debate_sessions() -> None:
    import backend.services.debate_service as ds

    ds._sessions.clear()
    ds._compiled_app = None
    yield
    ds._sessions.clear()
    ds._compiled_app = None


@pytest.fixture(autouse=True)
def mock_graph_and_retrieval() -> None:
    stub_hit = [
        {
            "id": "stub",
            "document": "stub doc",
            "metadata": {},
            "distance": 0.1,
            "score": 0.9,
        },
    ]
    patchers = (
        patch("src.graph.nodes.ProponentAgent", _FakeProponent),
        patch("src.graph.nodes.OpponentAgent", _FakeOpponent),
        patch("src.graph.nodes.AdjudicatorAgent", _FakeAdjudicator),
        patch("src.agents.proponent.query_vector_db", return_value=stub_hit),
        patch("src.agents.opponent.query_vector_db", return_value=stub_hit),
        patch(
            "backend.routes.knowledge_base.query_vector_db",
            return_value=[
                {
                    "id": "kb1",
                    "document": "policy excerpt",
                    "metadata": {"doc_type": "policy"},
                    "distance": 0.2,
                    "score": 0.83,
                },
            ],
        ),
    )
    for p in patchers:
        p.start()
    yield
    for p in reversed(patchers):
        p.stop()


def test_health_ok(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body.get("status") == "ok"


def test_kb_search_returns_results(client: TestClient) -> None:
    r = client.get("/kb/search", params={"q": "AI regulation", "top_k": 3})
    assert r.status_code == 200
    data = r.json()
    assert data["query"] == "AI regulation"
    assert data["top_k"] == 3
    assert len(data["results"]) >= 1


def test_debate_lifecycle(client: TestClient) -> None:
    start = client.post(
        "/debate/start",
        json={"topic": "Should AI be regulated?", "max_turns": 4},
    )
    assert start.status_code == 200
    debate_id = start.json()["debate_id"]

    status = client.get(f"/debate/{debate_id}/status")
    assert status.status_code == 200
    st_body = status.json()
    assert st_body["debate_id"] == debate_id
    assert st_body["run_status"] in {"pending", "running", "completed", "failed"}

    tr = client.get(f"/debate/{debate_id}/transcript")
    assert tr.status_code == 200
    assert "conversation_history" in tr.json()

    stop = client.post(f"/debate/{debate_id}/stop")
    assert stop.status_code == 200
    assert stop.json()["debate_status"] == "completed"


def test_debate_not_found(client: TestClient) -> None:
    r = client.get("/debate/00000000-0000-0000-0000-000000000000/status")
    assert r.status_code == 404
    err = r.json()
    assert "error" in err and "detail" in err
