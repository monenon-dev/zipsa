"""commute_time: 두 좌표 사이의 지하철 통근시간을 추정한다.

출발지에서 가까운 역까지 걷고, 지하철로 이동하고(역간 소요시간 + 환승 시간), 도착역에서 목적지까지 걷는다.
실시간 운행 정보가 아니라 정적 그래프 기반 추정치이며, 결과에 계산 가정을 함께 돌려준다.

그래프 파일(app/data/subway_graph.json) 형식. 빌드 스크립트가 공공데이터 CSV로 만든다.
    {
      "source": "출처 설명",
      "stations": {"2호선:강남": {"name": "강남", "line": "2호선", "lat": 37.49, "lng": 127.02}, ...},
      "rides": [["2호선:강남", "2호선:역삼", 2.0], ...],         # 같은 노선 인접역, 분, 양방향
      "transfers": [["2호선:강남", "신분당선:강남", 4.0], ...]   # 같은 역의 다른 노선, 분, 양방향
    }
"""

import heapq
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

from app.harness.registry import ToolError

GRAPH_PATH = Path(__file__).parent.parent / "data" / "subway_graph.json"

WALK_M_PER_MIN = 67  # 시속 약 4km
WALK_DETOUR = 1.3  # 직선거리 대비 실제 걷는 거리 보정
ACCESS_MAX_M = 1500  # 이 거리(보정 후) 안의 역만 타고 내리는 후보로 본다
BOARD_WAIT_MIN = 3.0  # 처음 탈 때 평균 대기시간

ASSUMPTIONS = [
    f"도보는 직선거리의 {WALK_DETOUR}배를 분당 {WALK_M_PER_MIN}m로 걷는다고 계산",
    f"처음 탈 때 대기시간 {BOARD_WAIT_MIN:g}분 포함",
    "실시간 운행 정보, 급행, 배차 간격은 반영하지 않음",
]

DESCRIPTION = (
    "서울 두 지점 사이의 지하철 통근시간을 추정한다. "
    "지원 노선은 서울교통공사 1~8호선뿐이다 (1호선은 서울역~청량리만, 9호선, 신분당선, 경의중앙선, 수인분당선, 공항철도 등은 없음). "
    "좌표는 geocode 결과를 쓴다. 결과는 정적 그래프 기반 추정치이며 경로(탈 역, 환승역, 내릴 역)와 계산 가정을 함께 준다. "
    "출발지나 도착지 근처에 지원 노선 역이 없으면 오류를 돌려준다. 버스는 계산하지 않는다."
)


class CommuteTimeInput(BaseModel):
    # 서울 경계를 약간 넉넉하게 감싼 범위 (nearby_poi와 같음)
    origin_lat: float = Field(ge=37.40, le=37.72, description="출발지 위도 (서울 범위)")
    origin_lng: float = Field(ge=126.73, le=127.20, description="출발지 경도 (서울 범위)")
    dest_lat: float = Field(ge=37.40, le=37.72, description="도착지 위도 (서울 범위)")
    dest_lng: float = Field(ge=126.73, le=127.20, description="도착지 경도 (서울 범위)")


@dataclass
class SubwayGraph:
    source: str
    stations: dict[str, dict]
    # node -> [(이웃 node, 분, "ride" 또는 "transfer")]
    adjacency: dict[str, list[tuple[str, float, str]]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "SubwayGraph":
        graph = cls(data["source"], data["stations"])
        graph.adjacency = {node: [] for node in data["stations"]}
        for kind, key in (("ride", "rides"), ("transfer", "transfers")):
            for a, b, minutes in data[key]:
                graph.adjacency[a].append((b, minutes, kind))
                graph.adjacency[b].append((a, minutes, kind))
        return graph


@lru_cache(maxsize=1)
def load_graph(path: Path = GRAPH_PATH) -> SubwayGraph:
    if not path.exists():
        raise ToolError("지하철 그래프 데이터가 아직 준비되지 않아 통근시간을 계산할 수 없습니다.")
    return SubwayGraph.from_dict(json.loads(path.read_text(encoding="utf-8")))


def distance_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """두 좌표 사이의 직선거리(m). 하버사인 공식."""
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def walk(lat1: float, lng1: float, lat2: float, lng2: float) -> tuple[float, float]:
    """(보정한 걷는 거리 m, 걷는 시간 분)"""
    meters = distance_m(lat1, lng1, lat2, lng2) * WALK_DETOUR
    return meters, meters / WALK_M_PER_MIN


def _access(graph: SubwayGraph, lat: float, lng: float) -> dict[str, tuple[float, float]]:
    """걸어서 갈 수 있는 역 node -> (걷는 거리 m, 분)"""
    result = {}
    for node, station in graph.stations.items():
        meters, minutes = walk(lat, lng, station["lat"], station["lng"])
        if meters <= ACCESS_MAX_M:
            result[node] = (meters, minutes)
    return result


def _dijkstra(graph: SubwayGraph, starts: dict[str, float]):
    dist = dict(starts)
    prev: dict[str, tuple[str, float, str]] = {}
    heap = [(d, node) for node, d in starts.items()]
    heapq.heapify(heap)
    while heap:
        d, node = heapq.heappop(heap)
        if d > dist[node]:
            continue
        for nxt, minutes, kind in graph.adjacency[node]:
            nd = d + minutes
            if nd < dist.get(nxt, math.inf):
                dist[nxt] = nd
                prev[nxt] = (node, minutes, kind)
                heapq.heappush(heap, (nd, nxt))
    return dist, prev


def _station_label(graph: SubwayGraph, node: str) -> str:
    station = graph.stations[node]
    name = station["name"] if station["name"].endswith("역") else f"{station['name']}역"  # 서울역, 신내역
    return f"{name} {station['line']}"


def _subway_legs(graph: SubwayGraph, path: list[str], prev: dict) -> list[dict]:
    """노드 경로를 노선별 탑승 구간과 환승으로 묶는다."""
    legs: list[dict] = []
    for node in path[1:]:
        before, minutes, kind = prev[node]
        if kind == "transfer":
            legs.append({
                "type": "transfer",
                "at": graph.stations[node]["name"],
                "from_line": graph.stations[before]["line"],
                "to_line": graph.stations[node]["line"],
                "minutes": minutes,
            })
        elif legs and legs[-1]["type"] == "subway":
            legs[-1]["to"] = graph.stations[node]["name"]
            legs[-1]["stops"] += 1
            legs[-1]["minutes"] += minutes
        else:
            legs.append({
                "type": "subway",
                "line": graph.stations[node]["line"],
                "from": graph.stations[before]["name"],
                "to": graph.stations[node]["name"],
                "stops": 1,
                "minutes": minutes,
            })
    return legs


def _round_leg(leg: dict) -> dict:
    return {**leg, "minutes": round(leg["minutes"])}


def commute_time(args: CommuteTimeInput, graph: SubwayGraph | None = None) -> dict:
    graph = graph or load_graph()
    origin = (args.origin_lat, args.origin_lng)
    dest = (args.dest_lat, args.dest_lng)

    starts = _access(graph, *origin)
    ends = _access(graph, *dest)
    if not starts or not ends:
        where = "출발지" if not starts else "도착지"
        raise ToolError(
            f"{where} 근처(걸어서 약 {ACCESS_MAX_M}m 안)에 지원 노선(1~8호선) 역이 없어 통근시간을 계산할 수 없습니다."
        )

    dist, prev = _dijkstra(graph, {node: minutes + BOARD_WAIT_MIN for node, (_, minutes) in starts.items()})
    reachable = [node for node in ends if node in dist]
    walk_only_m, walk_only_min = walk(*origin, *dest)

    best = min(reachable, key=lambda node: dist[node] + ends[node][1], default=None)
    if best is None or walk_only_min <= dist[best] + ends[best][1]:
        return {
            "estimate_min": round(walk_only_min),
            "walk_only": True,
            "legs": [{"type": "walk", "distance_m": round(walk_only_m), "minutes": round(walk_only_min)}],
            "transfers": 0,
            "assumptions": ASSUMPTIONS,
            "source": graph.source,
        }

    path = [best]
    while path[-1] in prev:
        path.append(prev[path[-1]][0])
    path.reverse()

    first_m, first_min = starts[path[0]]
    last_m, last_min = ends[best]
    subway_legs = _subway_legs(graph, path, prev)
    # 타기 전에 환승통로로 다른 노선 승강장까지 걷는 경우: 대기는 실제로 타는 승강장에서 하고 환승 횟수에 세지 않는다
    first_ride = next((i for i, leg in enumerate(subway_legs) if leg["type"] == "subway"), len(subway_legs))
    legs = [
        {"type": "walk", "to": _station_label(graph, path[0]), "distance_m": round(first_m), "minutes": first_min},
        *subway_legs[:first_ride],
        {"type": "wait", "minutes": BOARD_WAIT_MIN},
        *subway_legs[first_ride:],
        {"type": "walk", "from": _station_label(graph, best), "distance_m": round(last_m), "minutes": last_min},
    ]
    return {
        "estimate_min": round(dist[best] + last_min),
        "walk_only": False,
        "legs": [_round_leg(leg) for leg in legs],
        "transfers": sum(leg["type"] == "transfer" for leg in subway_legs[first_ride:]),
        "assumptions": ASSUMPTIONS,
        "source": graph.source,
    }
