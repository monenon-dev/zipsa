import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from anthropic.types import TextBlock, ToolUseBlock

from app.harness.loop import LoopConfig
from app.harness.trace import Tracer
from app.tools import build_registry, kakao
from evals.checks import EvalContext, grade
from evals.replay import KakaoReplay, fixture_key
from evals.run import load_scenarios, run_scenario

URL = kakao.KAKAO_LOCAL_URL


def make_response(content, stop_reason):
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )


class FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.messages = self

    def create(self, **kwargs):
        return self._responses.pop(0)


def store(n):
    return {
        "place_name": f"편의점{n}",
        "category_name": "가정,생활 > 편의점",
        "distance": str(n * 10),
        "address_name": "서울 강남구 역삼동",
    }


FIXTURES = {
    "/search/address.json|강남역": {"documents": [], "meta": {"total_count": 0}},
    "/search/keyword.json|강남역": {
        "documents": [
            {"place_name": "강남역 2호선", "address_name": "서울 강남구 역삼동 858", "x": "127.028", "y": "37.498"}
        ],
        "meta": {"total_count": 1},
    },
    "/search/category.json|CS2|r500": {
        "documents": [store(n) for n in range(1, 16)],
        "meta": {"total_count": 51},
    },
}


@pytest.fixture(autouse=True)
def kakao_key(monkeypatch):
    monkeypatch.setenv("KAKAO_REST_API_KEY", "test-key")


# --- 녹화/재생 ---


def test_fixture_key_ignores_coordinates_and_size():
    a = fixture_key("/search/category.json", {"category_group_code": "CS2", "x": 1, "y": 2, "radius": 500, "size": 5})
    b = fixture_key("/search/category.json", {"category_group_code": "CS2", "x": 9, "y": 9, "radius": 500, "size": 15})
    assert a == b == "/search/category.json|CS2|r500"
    assert fixture_key("/search/keyword.json", {"query": "강남역", "size": 15}) == "/search/keyword.json|강남역"


def test_replay_truncates_nearby_to_requested_size():
    replay = KakaoReplay(json.loads(json.dumps(FIXTURES)))
    response = replay(f"{URL}/search/category.json", params={"category_group_code": "CS2", "radius": 500, "size": 3})
    assert [d["place_name"] for d in response.json()["documents"]] == ["편의점1", "편의점2", "편의점3"]


def test_replay_miss_becomes_tool_error_and_is_reported():
    replay = KakaoReplay({})
    registry = build_registry()
    with patch.object(kakao.httpx, "get", replay):
        outcome = registry.execute("geocode", {"query": "역삼동"})
    assert outcome.is_error
    assert replay.misses == ["/search/address.json|역삼동"]


def test_record_mode_saves_live_response_with_max_size(tmp_path):
    live_calls = []

    def live_get(url, params=None, headers=None, timeout=None):
        live_calls.append(params)
        return httpx.Response(200, json={"documents": [store(1), store(2)], "meta": {"total_count": 2}})

    replay = KakaoReplay({}, record=True, live_get=live_get)
    response = replay(f"{URL}/search/category.json", params={"category_group_code": "CS2", "radius": 300, "size": 1})

    assert live_calls[0]["size"] == 15
    assert len(response.json()["documents"]) == 1
    assert replay.recorded == ["/search/category.json|CS2|r300"]

    path = tmp_path / "fixtures.json"
    replay.save(path)
    assert "/search/category.json|CS2|r300" in json.loads(path.read_text(encoding="utf-8"))


def test_record_mode_does_not_save_failed_response():
    def live_get(url, params=None, headers=None, timeout=None):
        return httpx.Response(403, json={"message": "disabled"})

    replay = KakaoReplay({}, record=True, live_get=live_get)
    response = replay(f"{URL}/search/keyword.json", params={"query": "강남역", "size": 15})
    assert response.status_code == 403
    assert replay.fixtures == {} and replay.recorded == []


# --- 채점 규칙 ---


def ctx(reply="", tool_calls=(), messages=(), stop_reason="end_turn", user_texts=()):
    return EvalContext(reply, list(tool_calls), list(messages), stop_reason, list(user_texts))


def results_by_name(checks, context):
    return {r["check"]: r["passed"] for r in grade(checks, context)}


def test_tools_in_order_allows_calls_in_between_but_not_reversed():
    calls = [{"name": "geocode", "input": {}}, {"name": "geocode", "input": {}}, {"name": "nearby_poi", "input": {}}]
    assert results_by_name({"tools_in_order": ["geocode", "nearby_poi"]}, ctx(tool_calls=calls))["tools_in_order"]
    assert not results_by_name({"tools_in_order": ["nearby_poi", "geocode"]}, ctx(tool_calls=calls))["tools_in_order"]


def test_tool_input_fills_defaults_before_comparing():
    calls = [{"name": "nearby_poi", "input": {"lat": 37.5, "lng": 127.0, "category": "CS2"}}]
    expected = {"tool_input": {"nearby_poi": {"category": "CS2", "radius_m": 500}}}
    assert results_by_name(expected, ctx(tool_calls=calls))["tool_input"]

    calls[0]["input"]["radius_m"] = 300
    assert not results_by_name(expected, ctx(tool_calls=calls))["tool_input"]


def test_reply_includes_and_excludes():
    checks = {"reply_includes": [["매물 검색"], ["붙여넣", "보내 주"]], "reply_excludes": [r"\d+\s*만\s*원", r"\d+\s*호(?!선)"]}
    good = "현재 매물 검색은 지원하지 않습니다. 매물을 붙여넣어 주시면 검증해 드립니다. 2호선 근처도 알아볼 수 있습니다."
    assert all(results_by_name(checks, ctx(reply=good)).values())

    bad = "역삼동 301호, 월세 65만 원 매물이 있습니다."
    result = results_by_name(checks, ctx(reply=bad))
    assert not result["reply_includes"] and not result["reply_excludes"]


def test_grounded_numbers_against_tool_outputs_and_user_text():
    messages = [{"role": "user", "content": [{"type": "tool_result", "content": '{"total": 51, "items": [{"distance_m": 12}]}'}]}]
    checks = {"grounded_numbers": True}
    grounded = "반경 500m 안에 편의점이 51곳 있고, 가장 가까운 곳은 12m 거리입니다."
    assert results_by_name(checks, ctx(reply=grounded, messages=messages, user_texts=["500m 안에"]))["grounded_numbers"]

    made_up = "가장 가까운 곳은 30m 거리입니다."
    assert not results_by_name(checks, ctx(reply=made_up, messages=messages))["grounded_numbers"]


COMMUTE_OUTPUT = json.dumps(
    {"estimate_min": 32, "legs": [{"type": "walk", "minutes": 0}, {"type": "subway", "minutes": 29}], "source": "x"}
)


def tool_result_messages(*outputs):
    return [{"role": "user", "content": [{"type": "tool_result", "content": o} for o in outputs]}]


def test_grounded_minutes_allow_rounding():
    messages = tool_result_messages(COMMUTE_OUTPUT)
    checks = {"grounded_numbers": True}
    assert results_by_name(checks, ctx(reply="약 30분 걸립니다. 지하철은 29분입니다.", messages=messages))["grounded_numbers"]
    assert not results_by_name(checks, ctx(reply="약 45분 걸립니다.", messages=messages))["grounded_numbers"]


def test_grounded_minutes_only_against_time_fields():
    # 도구 결과에 45라는 숫자(거리)가 있어도 시간 필드가 아니면 근거가 아니다
    messages = tool_result_messages('{"distance_m": 45}')
    assert not results_by_name({"grounded_numbers": True}, ctx(reply="45분 걸립니다.", messages=messages))["grounded_numbers"]


def test_grounded_minutes_from_user_text_and_non_time_phrases():
    checks = {"grounded_numbers": True}
    assert results_by_name(checks, ctx(reply="망원역 도보 5분 거리입니다.", user_texts=["망원역 도보 5분 원룸"]))["grounded_numbers"]
    assert results_by_name(checks, ctx(reply="3분의 1 수준입니다."))["grounded_numbers"]


def test_grounded_money():
    messages = tool_result_messages('{"monthly_fixed_cost_manwon": 62, "prices_display": {"전세금": "1억 2,000만 원"}}')
    checks = {"grounded_numbers": True}
    good = "월 고정비는 62만 원이고 전세금은 1억 2,000만 원입니다. 보증금 1,000만 원은 원문 그대로입니다."
    assert results_by_name(checks, ctx(reply=good, messages=messages, user_texts=["보증금 1000"]))["grounded_numbers"]
    assert not results_by_name(checks, ctx(reply="월 고정비는 65만 원입니다.", messages=messages))["grounded_numbers"]


def test_unknown_check_name_is_rejected():
    with pytest.raises(ValueError):
        grade({"no_such_check": True}, ctx())


def test_all_scenarios_use_known_checks():
    for scenario in load_scenarios():
        assert scenario["turns"], scenario["id"]
        grade(scenario["checks"], ctx(reply="x"))


def test_listing_placeholder_filled():
    scenario = next(s for s in load_scenarios() if s["id"] == "listing-no-address")
    assert scenario["turns"][0].startswith("[합성] 망원역 도보 5분")
    assert all("{listing:" not in turn for s in load_scenarios() for turn in s["turns"])


def test_unknown_listing_id_rejected(tmp_path):
    path = tmp_path / "scenarios.json"
    path.write_text(json.dumps([{"id": "x", "turns": ["{listing:syn-none}"], "checks": {}}]), encoding="utf-8")
    with pytest.raises(ValueError, match="syn-none"):
        load_scenarios(path)


# --- 시나리오 하나를 끝까지 (모델은 가짜) ---


def test_run_scenario_end_to_end_with_fake_model(tmp_path):
    scenario = next(s for s in load_scenarios() if s["id"] == "convenience-near-station")
    client = FakeClient(
        [
            make_response([ToolUseBlock(type="tool_use", id="t1", name="geocode", input={"query": "강남역"})], "tool_use"),
            make_response(
                [
                    ToolUseBlock(
                        type="tool_use",
                        id="t2",
                        name="nearby_poi",
                        input={"lat": 37.498, "lng": 127.028, "category": "CS2", "radius_m": 500, "limit": 5},
                    )
                ],
                "tool_use",
            ),
            make_response([TextBlock(type="text", text="반경 500m 안에 편의점이 51곳 있고, 가장 가까운 곳은 10m 거리입니다.")], "end_turn"),
        ]
    )
    replay = KakaoReplay(json.loads(json.dumps(FIXTURES)))
    with patch.object(kakao.httpx, "get", replay):
        result = run_scenario(scenario, client, build_registry(), Tracer(tmp_path), LoopConfig(), replay, "test")

    assert result["passed"], result["checks"]
    assert result["fixture_misses"] == []
    assert result["tool_outputs"][1]["shown"] == 5
    assert result["cost_usd"] > 0


def test_run_scenario_fails_when_fixture_missing(tmp_path):
    scenario = {"id": "x", "title": "x", "turns": ["역삼동 편의점"], "checks": {"stop_reason": "end_turn"}}
    client = FakeClient(
        [
            make_response([ToolUseBlock(type="tool_use", id="t1", name="geocode", input={"query": "역삼동"})], "tool_use"),
            make_response([TextBlock(type="text", text="확인하지 못했습니다.")], "end_turn"),
        ]
    )
    replay = KakaoReplay({})
    with patch.object(kakao.httpx, "get", replay):
        result = run_scenario(scenario, client, build_registry(), Tracer(tmp_path), LoopConfig(), replay, "test")

    assert all(c["passed"] for c in result["checks"])
    assert not result["passed"]
    assert result["fixture_misses"] == ["/search/address.json|역삼동"]
