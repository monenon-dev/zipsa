import csv

import httpx
import pytest

from app.data.build_subway_graph import (
    RIDES_CSV,
    TRANSFER_MIN,
    build_graph,
    fetch_master,
    normalize,
    parse_minutes,
    parse_rides,
)


def row(line, name, time):
    return {"호선": line, "역명": name, "소요시간": time}


def master(route, name, lat=37.5, lng=127.0):
    return {"ROUTE": route, "BLDN_NM": name, "LAT": str(lat), "LOT": str(lng)}


def test_parse_minutes():
    assert parse_minutes("01:30") == 1.5
    assert parse_minutes("02:10") == pytest.approx(2 + 10 / 60)
    assert parse_minutes("00:00") == 0


def test_normalize():
    assert normalize("총신대입구(이수)") == "총신대입구"
    assert normalize("신내역") == "신내"
    assert normalize(" 미아사거리 ") == "미아사거리"


def test_parse_rides_line_start_and_loop():
    rows = [
        row("2", "시청", "00:00"),
        row("2", "을지로입구", "01:30"),
        row("2", "시청", "01:00"),  # 순환선이 시청으로 돌아온다
        row("3", "지축", "00:00"),
        row("3", "구파발", "03:00"),
    ]
    assert parse_rides(rows) == [
        ("2호선", "시청", "을지로입구", 1.5),
        ("2호선", "을지로입구", "시청", 1.0),
        ("3호선", "지축", "구파발", 3.0),
    ]


def test_parse_rides_branch_starts_at_junction():
    rows = [row("2", "성수", "00:00"), row("2", "건대입구", "01:30"), row("2", "용답", "03:00"), row("2", "신답", "01:30")]
    rides = parse_rides(rows)
    assert ("2호선", "성수", "용답", 3.0) in rides
    assert ("2호선", "건대입구", "용답", 3.0) not in rides
    assert rides[-1] == ("2호선", "용답", "신답", 1.5)


def test_parse_rides_rejects_unknown_branch():
    with pytest.raises(ValueError, match="BRANCH_STARTS"):
        parse_rides([row("9", "개화", "01:00")])


def test_real_csv_parses():
    # 실제 원본 CSV: 1~8호선 279행, 호선마다 시작역 1행씩
    with RIDES_CSV.open(encoding="cp949", newline="") as f:
        rides = parse_rides(list(csv.DictReader(f)))
    assert len(rides) == 279 - 8
    assert ("2호선", "신도림", "도림천", 1.5) in rides
    assert ("5호선", "강동", "둔촌동", pytest.approx(1 + 50 / 60, abs=0.01)) in rides


def test_build_graph_transfers_and_coords():
    rides = [("1호선", "서울역", "시청", 2.0), ("2호선", "시청", "을지로입구", 1.5), ("4호선", "사당", "총신대입구", 1.5), ("7호선", "이수", "남성", 1.3)]
    rows = [
        master("1호선", "서울역", 37.556, 126.972),
        master("1호선", "시청"),
        master("2호선", "시청"),
        master("2호선", "을지로입구"),
        master("4호선", "사당"),
        master("4호선", "총신대입구(이수)"),
        master("7호선", "이수"),
        master("7호선", "남성"),
    ]
    graph = build_graph(rides, rows)

    assert graph["stations"]["1호선:서울역"] == {"name": "서울역", "line": "1호선", "lat": 37.556, "lng": 126.972}
    assert ["1호선:시청", "2호선:시청", TRANSFER_MIN] in graph["transfers"]
    assert ["4호선:총신대입구", "7호선:이수", TRANSFER_MIN] in graph["transfers"]
    assert ["1호선:서울역", "1호선:시청", 2.0] in graph["rides"]


def test_renamed_station():
    assert parse_rides([row("4", "당고개", "00:00"), row("4", "상계", "01:30")]) == [("4호선", "불암산", "상계", 1.5)]


def test_coord_alias():
    rides = [("7호선", "건대입구", "자양", 1.5)]
    graph = build_graph(rides, [master("7호선", "건대입구"), master("7호선", "뚝섬유원지", 37.53, 127.06)])
    assert graph["stations"]["7호선:자양"]["lat"] == 37.53


def test_build_graph_reports_missing_coords():
    with pytest.raises(ValueError, match="2호선:을지로입구"):
        build_graph([("2호선", "시청", "을지로입구", 1.5)], [master("2호선", "시청")])


@pytest.mark.parametrize(
    "result",
    [httpx.Response(500, text="error"), httpx.ConnectError("down")],
)
def test_fetch_master_hides_key(monkeypatch, result):
    def fake_get(url, timeout=None):
        if isinstance(result, Exception):
            raise result
        return httpx.Response(result.status_code, text=result.text, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    with pytest.raises(RuntimeError) as info:
        fetch_master("SECRET-KEY-123")

    assert "SECRET-KEY-123" not in str(info.value)
    # 원래 httpx 예외(URL 포함)가 예외 체인으로 출력되지 않아야 한다
    assert info.value.__cause__ is None
    assert info.value.__context__ is None or info.value.__suppress_context__
