import json
from pathlib import Path

import pytest

from app.harness.registry import ToolError, ToolRegistry
from app.tools import build_registry
from app.tools.commute_time import (
    BOARD_WAIT_MIN,
    DESCRIPTION,
    CommuteTimeInput,
    SubwayGraph,
    commute_time,
    load_graph,
)

# 테스트용 가짜 그래프. 1호선 가-나-다(동서), 2호선 다-라(남북), 다에서 환승.
FAKE_GRAPH = {
    "source": "테스트용 가짜 그래프",
    "stations": {
        "1호선:가": {"name": "가", "line": "1호선", "lat": 37.50, "lng": 126.90},
        "1호선:나": {"name": "나", "line": "1호선", "lat": 37.50, "lng": 126.95},
        "1호선:다": {"name": "다", "line": "1호선", "lat": 37.50, "lng": 127.00},
        "2호선:다": {"name": "다", "line": "2호선", "lat": 37.50, "lng": 127.00},
        "2호선:라": {"name": "라", "line": "2호선", "lat": 37.55, "lng": 127.00},
    },
    "rides": [["1호선:가", "1호선:나", 5], ["1호선:나", "1호선:다", 5], ["2호선:다", "2호선:라", 6]],
    "transfers": [["1호선:다", "2호선:다", 4]],
}


@pytest.fixture
def registry():
    graph = SubwayGraph.from_dict(FAKE_GRAPH)
    registry = ToolRegistry()
    registry.register("commute_time", DESCRIPTION, CommuteTimeInput)(lambda args: commute_time(args, graph))
    return registry


def run(registry, tool_input):
    outcome = registry.execute("commute_time", tool_input)
    return outcome.is_error, (outcome.content if outcome.is_error else json.loads(outcome.content))


def test_route_with_transfer(registry):
    is_error, result = run(registry, {"origin_lat": 37.50, "origin_lng": 126.90, "dest_lat": 37.55, "dest_lng": 127.00})

    assert not is_error
    assert result["walk_only"] is False
    assert result["estimate_min"] == round(BOARD_WAIT_MIN + 5 + 5 + 4 + 6)
    assert result["transfers"] == 1
    assert [leg["type"] for leg in result["legs"]] == ["walk", "wait", "subway", "transfer", "subway", "walk"]
    first_ride, transfer, second_ride = result["legs"][2:5]
    assert first_ride == {"type": "subway", "line": "1호선", "from": "가", "to": "다", "stops": 2, "minutes": 10}
    assert transfer == {"type": "transfer", "at": "다", "from_line": "1호선", "to_line": "2호선", "minutes": 4}
    assert second_ride["line"] == "2호선" and second_ride["to"] == "라"
    assert result["legs"][0]["to"] == "가역 1호선"
    assert result["assumptions"] and result["source"] == "테스트용 가짜 그래프"


def test_walk_only_when_faster(registry):
    # 약 260m 떨어진 두 지점: 걷는 게 대기시간 포함 지하철보다 빠르다
    is_error, result = run(registry, {"origin_lat": 37.50, "origin_lng": 126.90, "dest_lat": 37.50, "dest_lng": 126.903})

    assert not is_error
    assert result["walk_only"] is True
    assert result["transfers"] == 0
    assert [leg["type"] for leg in result["legs"]] == ["walk"]


def test_boards_at_nearer_station(registry):
    # 나 근처에서 출발하면 가까지 걸어가지 않고 나에서 탄다
    is_error, result = run(registry, {"origin_lat": 37.501, "origin_lng": 126.95, "dest_lat": 37.55, "dest_lng": 127.00})

    assert not is_error
    assert result["legs"][2]["from"] == "나"
    assert result["legs"][2]["stops"] == 1


def test_transfer_before_boarding_not_counted():
    # 1호선:다와 2호선:다 출입구가 400m 떨어져 있고, 출발지는 1호선:다 바로 위.
    # 환승통로(1분)로 2호선 승강장에 가는 게 밖으로 걷는 것보다 빠르다.
    data = json.loads(json.dumps(FAKE_GRAPH))
    data["stations"]["2호선:다"]["lat"] = 37.5036
    data["transfers"] = [["1호선:다", "2호선:다", 1]]
    graph = SubwayGraph.from_dict(data)

    result = commute_time(CommuteTimeInput(origin_lat=37.50, origin_lng=127.00, dest_lat=37.55, dest_lng=127.00), graph)

    assert [leg["type"] for leg in result["legs"]] == ["walk", "transfer", "wait", "subway", "walk"]
    assert result["transfers"] == 0


def test_no_station_near_origin(registry):
    is_error, content = run(registry, {"origin_lat": 37.65, "origin_lng": 127.15, "dest_lat": 37.55, "dest_lng": 127.00})

    assert is_error
    assert "출발지" in content and "1~8호선" in content


def test_no_station_near_dest(registry):
    is_error, content = run(registry, {"origin_lat": 37.50, "origin_lng": 126.90, "dest_lat": 37.65, "dest_lng": 127.15})

    assert is_error
    assert "도착지" in content


def test_outside_seoul_rejected(registry):
    is_error, content = run(registry, {"origin_lat": 35.16, "origin_lng": 129.16, "dest_lat": 37.55, "dest_lng": 127.00})

    assert is_error
    assert "입력 검증 실패" in content


def test_missing_graph_file(tmp_path: Path):
    with pytest.raises(ToolError, match="준비되지 않아"):
        load_graph(tmp_path / "없음.json")


def test_registered_with_real_graph():
    # 실제 그래프(app/data/subway_graph.json): 홍대입구 -> 강남은 2호선 한 번에 30분 안팎
    outcome = build_registry().execute(
        "commute_time", {"origin_lat": 37.5572, "origin_lng": 126.9245, "dest_lat": 37.4979, "dest_lng": 127.0276}
    )
    result = json.loads(outcome.content)

    assert not outcome.is_error
    assert 25 <= result["estimate_min"] <= 40
    assert result["transfers"] == 0
