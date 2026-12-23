from fastapi.testclient import TestClient

from app import main
from tests.test_loop import FakeClient, make_response, text, tool_use


def test_chat_keeps_history_per_session(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(main, "tracer", main.Tracer(tmp_path))
    fake = FakeClient(
        [
            make_response([tool_use("geocode", {"query": "강남역"})], "tool_use"),
            make_response([text("첫 답변")], "end_turn"),
            make_response([text("두 번째 답변")], "end_turn"),
        ]
    )
    monkeypatch.setattr(main, "get_client", lambda: fake)
    # 키가 없으면 geocode는 네트워크 호출 없이 is_error 결과를 낸다.
    monkeypatch.delenv("KAKAO_REST_API_KEY", raising=False)
    client = TestClient(main.app)

    first = client.post("/chat", json={"session_id": "s1", "message": "강남역"}).json()
    second = client.post("/chat", json={"session_id": "s1", "message": "고마워요"}).json()

    assert first["reply"] == "첫 답변"
    assert first["tool_calls"][0]["name"] == "geocode"
    assert second["reply"] == "두 번째 답변"
    # 두 번째 요청은 앞선 대화 4개 + 새 질문 1개를 담아 나간다.
    assert fake.requests[2]["message_count"] == 5
    main.sessions.clear()


def test_chat_without_api_key_returns_503(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = TestClient(main.app)

    response = client.post("/chat", json={"session_id": "s1", "message": "안녕"})

    assert response.status_code == 503
    assert "ANTHROPIC_API_KEY" in response.json()["detail"]
