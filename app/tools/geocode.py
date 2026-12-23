"""geocode: 주소나 장소 이름을 좌표로 바꾼다.

카카오 주소 검색을 먼저 하고, 서울 결과가 없으면 키워드(장소명) 검색을 한다.
서비스 범위가 서울이므로 서울 밖 결과는 버린다.
"""

from pydantic import BaseModel, Field

from app.harness.registry import ToolError, limit_items
from app.tools.kakao import kakao_get

MAX_CANDIDATES = 3

DESCRIPTION = (
    "서울의 주소나 장소 이름을 좌표(lat, lng)로 바꾼다. 주소 검색을 먼저 하고, 결과가 없으면 장소명 검색을 한다. "
    "후보를 최대 3개 반환하며 서울 밖 결과는 제외한다. 주변 시설을 찾기 전에 먼저 호출한다."
)


class GeocodeInput(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=100,
        description="주소 또는 장소 이름. 예: '강남역', '서울 강남구 테헤란로 152'",
    )


def _from_address(doc: dict) -> dict:
    road = doc.get("road_address") or {}
    return {
        "name": doc["address_name"],
        "address": road.get("address_name") or doc["address_name"],
        "lat": float(doc["y"]),
        "lng": float(doc["x"]),
    }


def _from_keyword(doc: dict) -> dict:
    return {
        "name": doc["place_name"],
        "address": doc.get("road_address_name") or doc["address_name"],
        "lat": float(doc["y"]),
        "lng": float(doc["x"]),
    }


def _in_seoul(candidate: dict) -> bool:
    return candidate["address"].startswith("서울")


def geocode(args: GeocodeInput) -> dict:
    data = kakao_get("/search/address.json", {"query": args.query, "size": 10})
    candidates = [c for c in map(_from_address, data["documents"]) if _in_seoul(c)]
    source = "address"

    if not candidates:
        data = kakao_get("/search/keyword.json", {"query": args.query, "size": 15})
        candidates = [c for c in map(_from_keyword, data["documents"]) if _in_seoul(c)]
        source = "keyword"

    if not candidates:
        raise ToolError(
            f"'{args.query}'에 해당하는 서울 지역 주소나 장소를 찾지 못했습니다. "
            "더 구체적인 장소명이나 도로명 주소로 다시 시도하세요."
        )

    return {"query": args.query, "source": source, **limit_items(candidates, MAX_CANDIDATES)}
