import json

import httpx
import pytest

from app.tools import build_registry
from app.tools import kakao


class FakeKakao:
    """경로별로 미리 정한 응답을 돌려주고 요청을 기록하는 httpx.get 대역."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def __call__(self, url, params=None, headers=None, timeout=None):
        path = url.removeprefix(kakao.KAKAO_LOCAL_URL)
        self.calls.append({"path": path, "params": params, "headers": headers})
        result = self.routes[path]
        # 리스트면 호출마다 차례로 돌려준다 (마지막 것은 계속 반복)
        if isinstance(result, list):
            result = result.pop(0) if len(result) > 1 else result[0]
        if isinstance(result, Exception):
            raise result
        status, body = result
        return httpx.Response(status, json=body, request=httpx.Request("GET", url))


@pytest.fixture
def registry():
    return build_registry()


@pytest.fixture(autouse=True)
def kakao_key(monkeypatch):
    monkeypatch.setenv("KAKAO_REST_API_KEY", "test-key")


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(kakao.time, "sleep", sleeps.append)
    return sleeps


def use_fake(monkeypatch, routes):
    fake = FakeKakao(routes)
    monkeypatch.setattr(kakao.httpx, "get", fake)
    return fake


def run(registry, name, tool_input):
    outcome = registry.execute(name, tool_input)
    return outcome.is_error, (outcome.content if outcome.is_error else json.loads(outcome.content))


def address_doc(address, x, y, road=None):
    return {"address_name": address, "x": str(x), "y": str(y), "road_address": {"address_name": road} if road else None}


def place_doc(name, address, x="127.0", y="37.5", distance=None, category="가정,생활 > 편의점"):
    doc = {"place_name": name, "address_name": address, "road_address_name": "", "x": x, "y": y, "category_name": category}
    if distance is not None:
        doc["distance"] = str(distance)
    return doc


# --- geocode ---


def test_geocode_address_hit(monkeypatch, registry):
    fake = use_fake(
        monkeypatch,
        {
            "/search/address.json": (
                200,
                {"documents": [address_doc("서울 강남구 역삼동 737", 127.036, 37.500, "서울 강남구 테헤란로 152")]},
            )
        },
    )

    is_error, result = run(registry, "geocode", {"query": "서울 강남구 테헤란로 152"})

    assert not is_error
    assert result["source"] == "address"
    assert result["items"][0] == {
        "name": "서울 강남구 역삼동 737",
        "address": "서울 강남구 테헤란로 152",
        "lat": 37.5,
        "lng": 127.036,
    }
    assert fake.calls[0]["headers"]["Authorization"] == "KakaoAK test-key"
    assert len(fake.calls) == 1


def test_geocode_falls_back_to_keyword_and_filters_seoul(monkeypatch, registry):
    docs = [place_doc("강남역 2호선", "서울 강남구 역삼동 858")] * 4 + [place_doc("강남역", "경기 수원시 어딘가")]
    fake = use_fake(
        monkeypatch,
        {
            "/search/address.json": (200, {"documents": []}),
            "/search/keyword.json": (200, {"documents": docs}),
        },
    )

    is_error, result = run(registry, "geocode", {"query": "강남역"})

    assert not is_error
    assert result["source"] == "keyword"
    assert result["shown"] == 3
    assert result["note"] == "총 4건 중 3건 표시"
    assert all(item["address"].startswith("서울") for item in result["items"])
    assert [c["path"] for c in fake.calls] == ["/search/address.json", "/search/keyword.json"]


def test_geocode_not_found_is_error(monkeypatch, registry):
    use_fake(
        monkeypatch,
        {
            "/search/address.json": (200, {"documents": []}),
            "/search/keyword.json": (200, {"documents": [place_doc("해운대", "부산 해운대구")]}),
        },
    )

    is_error, message = run(registry, "geocode", {"query": "해운대"})

    assert is_error
    assert "서울 지역" in message


# --- nearby_poi ---


def test_nearby_poi_category(monkeypatch, registry):
    fake = use_fake(
        monkeypatch,
        {
            "/search/category.json": (
                200,
                {
                    "meta": {"total_count": 27},
                    "documents": [
                        place_doc("GS25 B", "서울 강남구 2", distance=120),
                        place_doc("CU A", "서울 강남구 1", distance=45),
                    ],
                },
            )
        },
    )

    is_error, result = run(registry, "nearby_poi", {"lat": 37.498, "lng": 127.028, "category": "CS2", "limit": 2})

    assert not is_error
    assert [item["name"] for item in result["items"]] == ["CU A", "GS25 B"]
    assert set(result["items"][0]) == {"name", "category", "distance_m", "address"}
    assert result["note"] == "총 27건 중 2건 표시"
    assert result["search"] == "편의점"
    params = fake.calls[0]["params"]
    assert params["category_group_code"] == "CS2"
    assert params["radius"] == 500
    assert params["x"] == 127.028 and params["y"] == 37.498


def test_nearby_poi_keyword(monkeypatch, registry):
    fake = use_fake(
        monkeypatch,
        {"/search/keyword.json": (200, {"meta": {"total_count": 1}, "documents": [place_doc("헬스장", "서울", distance=300)]})},
    )

    is_error, result = run(registry, "nearby_poi", {"lat": 37.5, "lng": 127.0, "keyword": "헬스장", "radius_m": 1000})

    assert not is_error
    assert fake.calls[0]["params"]["query"] == "헬스장"
    assert fake.calls[0]["params"]["radius"] == 1000


@pytest.mark.parametrize(
    "tool_input, expected",
    [
        ({"lat": 37.5, "lng": 127.0}, "정확히 하나"),
        ({"lat": 37.5, "lng": 127.0, "category": "CS2", "keyword": "편의점"}, "정확히 하나"),
        ({"lat": 37.5, "lng": 127.0, "category": "GYM"}, "category"),
        ({"lat": 35.1, "lng": 129.0, "category": "CS2"}, "lat"),
    ],
)
def test_nearby_poi_validation(monkeypatch, registry, tool_input, expected):
    fake = use_fake(monkeypatch, {})

    is_error, message = run(registry, "nearby_poi", tool_input)

    assert is_error
    assert "입력 검증 실패" in message
    assert expected in message
    assert fake.calls == []


# --- 카카오 공통 오류 처리 ---


def test_missing_key(monkeypatch, registry):
    monkeypatch.delenv("KAKAO_REST_API_KEY")

    is_error, message = run(registry, "geocode", {"query": "강남역"})

    assert is_error
    assert "KAKAO_REST_API_KEY" in message


@pytest.mark.parametrize(
    "response, expected",
    [
        (httpx.ReadTimeout("timeout"), "시간이 초과"),
        ((429, {"errorType": "RequestThrottled"}), "호출 한도"),
        ((401, {"errorType": "AccessDeniedError"}), "인증"),
        ((500, {"msg": "boom"}), "HTTP 500"),
    ],
)
def test_kakao_failures_become_tool_errors(monkeypatch, registry, response, expected):
    use_fake(monkeypatch, {"/search/address.json": response})

    is_error, message = run(registry, "geocode", {"query": "강남역"})

    assert is_error
    assert expected in message
    assert "test-key" not in message


# --- 일시적 오류 재시도 ---

GEOCODE_HIT = (200, {"documents": [address_doc("서울 강남구 역삼동 737", 127.036, 37.500)]})


@pytest.mark.parametrize("first_failure", [httpx.ReadTimeout("timeout"), httpx.ConnectError("down"), (503, {"msg": "busy"})])
def test_transient_failure_retried(monkeypatch, registry, no_sleep, first_failure):
    fake = use_fake(monkeypatch, {"/search/address.json": [first_failure, GEOCODE_HIT]})

    is_error, result = run(registry, "geocode", {"query": "서울 강남구 테헤란로 152"})

    assert not is_error
    assert result["items"][0]["lat"] == 37.5
    assert len(fake.calls) == 2
    assert no_sleep == [kakao.RETRY_BACKOFF_SECONDS]


def test_gives_up_after_max_attempts(monkeypatch, registry, no_sleep):
    fake = use_fake(monkeypatch, {"/search/address.json": [httpx.ReadTimeout("timeout")]})

    is_error, message = run(registry, "geocode", {"query": "강남역"})

    assert is_error
    assert f"{kakao.MAX_ATTEMPTS}번 시도" in message and "다시 시도하지" in message
    assert len(fake.calls) == kakao.MAX_ATTEMPTS
    assert no_sleep == [kakao.RETRY_BACKOFF_SECONDS, kakao.RETRY_BACKOFF_SECONDS * 2]


@pytest.mark.parametrize("status", [429, 401, 400])
def test_client_errors_not_retried(monkeypatch, registry, status):
    fake = use_fake(monkeypatch, {"/search/address.json": (status, {"msg": "no"})})

    is_error, _ = run(registry, "geocode", {"query": "강남역"})

    assert is_error
    assert len(fake.calls) == 1
