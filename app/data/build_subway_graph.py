"""지하철 그래프(subway_graph.json) 빌드 스크립트.

실행: python -m app.data.build_subway_graph
필요: .env의 SEOUL_OPEN_API_KEY (서울 열린데이터광장 인증키)

입력
- 역간 소요시간: seoul_metro_rides_240810.csv
  서울교통공사 역간거리 및 소요시간 (서울 열린데이터광장 OA-12034, 공공누리 1유형). 원본(cp949) 그대로 둔다.
  같은 호선 안에서 행 순서대로 이어진다. 소요시간 00:00인 행은 구간의 시작역이다.
  지선은 시작역 행 없이 바로 이어 붙어 있어서 BRANCH_STARTS로 분기역을 지정한다.
- 역 좌표: 서울시 역사마스터 정보 OpenAPI (OA-21232, subwayStationMaster)

한계
- 서울교통공사 운영 구간만 있다. 1호선은 서울역~청량리뿐이고 9호선, 신분당선, 경의중앙선 등은 없다.
- 6호선 응암순환 구간은 실제로는 한 방향으로만 돌지만 양방향으로 넣는다.
- 환승 시간은 역마다 다르지만 일괄 TRANSFER_MIN분으로 가정한다.
"""

import csv
import json
import os
import re
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

DATA_DIR = Path(__file__).parent
RIDES_CSV = DATA_DIR / "seoul_metro_rides_240810.csv"
OUTPUT = DATA_DIR / "subway_graph.json"
MASTER_URL = "http://openapi.seoul.go.kr:8088/{key}/json/subwayStationMaster/{start}/{end}/"

TRANSFER_MIN = 4.0

# (호선, 지선 첫 역) -> 분기역. 지선 행은 본선 바로 뒤에 시작역 없이 이어진다.
BRANCH_STARTS = {
    ("2호선", "용답"): "성수",  # 성수지선
    ("2호선", "도림천"): "신도림",  # 신정지선
    ("5호선", "둔촌동"): "강동",  # 마천지선
}

# 이름이 달라도 같은 역인 환승
EXTRA_TRANSFERS = [("4호선:총신대입구", "7호선:이수")]

# CSV(2024.8 기준) 이후 바뀐 역 이름. 그래프에는 현재 이름을 쓴다.
RENAMED = {"당고개": "불암산"}

# 역사마스터에서 좌표를 찾을 때 쓸 (호선, 역). 마스터가 옛 이름이거나 해당 호선 행이 없는 경우.
COORD_ALIASES = {
    ("7호선", "자양"): ("7호선", "뚝섬유원지"),
    ("2호선", "까치산"): ("5호선", "까치산"),
}

SOURCE = (
    "서울교통공사 역간거리 및 소요시간(2024.8.10 기준, 서울 열린데이터광장 OA-12034), "
    "서울시 역사마스터 정보(OA-21232). 서울교통공사 운영 1~8호선 구간만 포함(1호선은 서울역~청량리). "
    f"환승 시간은 일괄 {TRANSFER_MIN:g}분 가정"
)


def normalize(name: str) -> str:
    """역 이름 비교용. 괄호 부기와 끝의 '역'을 뗀다. ('총신대입구(이수)' -> '총신대입구', '신내역' -> '신내')"""
    name = re.sub(r"\(.*?\)", "", name).strip()
    return name.removesuffix("역") or name


def parse_minutes(text: str) -> float:
    minutes, seconds = text.strip().split(":")
    return int(minutes) + int(seconds) / 60


def parse_rides(rows: list[dict]) -> list[tuple[str, str, str, float]]:
    """CSV 행 -> [(호선, 역 A, 역 B, 분)]. 역 이름은 CSV 표기(앞뒤 공백만 제거)."""
    rides = []
    prev: tuple[str, str] | None = None
    for row in rows:
        line = f"{row['호선'].strip()}호선"
        name = row["역명"].strip()
        name = RENAMED.get(name, name)
        minutes = parse_minutes(row["소요시간"])
        if minutes == 0:
            prev = (line, name)
            continue
        if (line, name) in BRANCH_STARTS:
            prev = (line, BRANCH_STARTS[(line, name)])
        if prev is None or prev[0] != line:
            raise ValueError(f"앞 역이 없는 구간입니다: {line} {name}. 지선이면 BRANCH_STARTS에 추가하세요.")
        rides.append((line, prev[1], name, round(minutes, 2)))
        prev = (line, name)
    return rides


def build_graph(rides: list[tuple[str, str, str, float]], master_rows: list[dict]) -> dict:
    """역간 구간과 역사마스터 행으로 그래프 dict를 만든다. 좌표를 못 찾은 역이 있으면 목록과 함께 실패한다."""
    coords = {(row["ROUTE"].strip(), normalize(row["BLDN_NM"])): (float(row["LAT"]), float(row["LOT"])) for row in master_rows}

    stations: dict[str, dict] = {}
    missing = []
    for line, *names, _ in rides:
        for name in names:
            node = f"{line}:{name}"
            if node in stations:
                continue
            alias_line, alias_name = COORD_ALIASES.get((line, name), (line, name))
            coord = coords.get((alias_line, normalize(alias_name)))
            if coord is None:
                missing.append(node)
                continue
            stations[node] = {"name": name, "line": line, "lat": coord[0], "lng": coord[1]}
    if missing:
        raise ValueError(f"역사마스터에서 좌표를 찾지 못한 역 {len(missing)}개: {', '.join(sorted(set(missing)))}")

    by_name: dict[str, list[str]] = {}
    for node, station in stations.items():
        by_name.setdefault(normalize(station["name"]), []).append(node)
    transfers = [
        [a, b, TRANSFER_MIN]
        for nodes in by_name.values()
        for i, a in enumerate(nodes)
        for b in nodes[i + 1:]
    ]
    transfers += [[a, b, TRANSFER_MIN] for a, b in EXTRA_TRANSFERS]

    return {
        "source": SOURCE,
        "stations": stations,
        "rides": [[f"{line}:{a}", f"{line}:{b}", minutes] for line, a, b, minutes in rides],
        "transfers": transfers,
    }


def fetch_master(key: str) -> list[dict]:
    rows: list[dict] = []
    start = 1
    while True:
        # 키가 URL 경로에 들어가므로 httpx 예외 메시지(URL 포함)와 예외 체인을 그대로 내보내지 않는다
        try:
            response = httpx.get(MASTER_URL.format(key=key, start=start, end=start + 999), timeout=20)
        except httpx.HTTPError as e:
            raise RuntimeError(f"역사마스터 API 호출 실패 ({type(e).__name__})") from None
        if response.status_code != 200:
            raise RuntimeError(f"역사마스터 API 오류 (HTTP {response.status_code})")
        body = response.json().get("subwayStationMaster")
        if body is None:
            # 키는 URL에 들어 있으므로 응답 본문만 보여 준다
            raise RuntimeError(f"역사마스터 API 오류: {response.text[:200]}")
        rows += body["row"]
        if len(rows) >= body["list_total_count"]:
            return rows
        start += 1000


def main() -> None:
    load_dotenv()
    key = os.getenv("SEOUL_OPEN_API_KEY")
    if not key:
        sys.exit("SEOUL_OPEN_API_KEY가 .env에 없습니다. 서울 열린데이터광장에서 인증키를 발급받아 넣어 주세요.")

    with RIDES_CSV.open(encoding="cp949", newline="") as f:
        rides = parse_rides(list(csv.DictReader(f)))
    graph = build_graph(rides, fetch_master(key))
    OUTPUT.write_text(json.dumps(graph, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"역 {len(graph['stations'])}개, 구간 {len(graph['rides'])}개, 환승 {len(graph['transfers'])}개 -> {OUTPUT}")


if __name__ == "__main__":
    main()
