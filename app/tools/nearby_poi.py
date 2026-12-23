"""nearby_poi: 좌표 주변 시설을 카테고리 또는 키워드로 찾는다.

카테고리가 있는 시설은 카카오 카테고리 검색, 헬스장처럼 카테고리가 없는 시설은 키워드 검색을 쓴다.
결과는 {name, category, distance_m, address}만 남기고 거리순으로 정렬한다.
"""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.harness.registry import limit_items
from app.tools.kakao import kakao_get

CATEGORY_CODES = {
    "SW8": "지하철역",
    "CS2": "편의점",
    "MT1": "대형마트",
    "HP8": "병원",
    "PM9": "약국",
    "CE7": "카페",
    "FD6": "음식점",
    "BK9": "은행",
}

DESCRIPTION = (
    "서울의 좌표 주변 시설을 거리순으로 찾는다. category와 keyword 중 정확히 하나만 넣는다. "
    "category 코드: " + ", ".join(f"{code}({label})" for code, label in CATEGORY_CODES.items()) + ". "
    "목록에 없는 시설(헬스장, 세탁소 등)은 keyword로 검색한다. 좌표는 geocode 결과를 쓴다."
)


class NearbyPoiInput(BaseModel):
    # 서울 경계를 약간 넉넉하게 감싼 범위
    lat: float = Field(ge=37.40, le=37.72, description="위도 (서울 범위)")
    lng: float = Field(ge=126.73, le=127.20, description="경도 (서울 범위)")
    category: Literal["SW8", "CS2", "MT1", "HP8", "PM9", "CE7", "FD6", "BK9"] | None = Field(
        default=None, description="카카오 카테고리 코드"
    )
    keyword: str | None = Field(default=None, min_length=1, max_length=50, description="카테고리가 없는 시설 검색어")
    radius_m: int = Field(default=500, ge=1, le=20000, description="검색 반경(m)")
    limit: int = Field(default=10, ge=1, le=15, description="최대 결과 수")

    @model_validator(mode="after")
    def exactly_one_of_category_or_keyword(self) -> "NearbyPoiInput":
        if (self.category is None) == (self.keyword is None):
            raise ValueError("category와 keyword 중 정확히 하나만 넣어야 합니다")
        return self


def _to_item(doc: dict) -> dict:
    return {
        "name": doc["place_name"],
        "category": doc["category_name"],
        "distance_m": int(doc["distance"]),
        "address": doc.get("road_address_name") or doc["address_name"],
    }


def nearby_poi(args: NearbyPoiInput) -> dict:
    params = {
        "x": args.lng,
        "y": args.lat,
        "radius": args.radius_m,
        "sort": "distance",
        "size": args.limit,
    }
    if args.category:
        data = kakao_get("/search/category.json", {**params, "category_group_code": args.category})
    else:
        data = kakao_get("/search/keyword.json", {**params, "query": args.keyword})

    items = sorted(map(_to_item, data["documents"]), key=lambda item: item["distance_m"])
    return {
        "search": CATEGORY_CODES[args.category] if args.category else args.keyword,
        "radius_m": args.radius_m,
        **limit_items(items, args.limit, total=data["meta"]["total_count"]),
    }
