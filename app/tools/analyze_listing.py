"""analyze_listing: 사용자가 붙여넣은 매물 텍스트를 구조화한 값을 검증하고 정리한다.

추출은 모델이 한다. 모델이 원문(raw_text)과 함께 추출한 값을 넘기면 이 도구는
- 금액을 만원 단위로 정리하고 면적을 ㎡와 평으로 맞추고 월 고정비를 계산한다.
- 필수 항목(주소, 거래 유형, 가격) 중 빠진 것을 알려 준다.
- 추출한 값이 원문의 해당 항목 자리에 있는지 대조해, 없으면 unverified_fields로 표시한다.
  월세는 "월세" 뒤나 "500/50"의 오른쪽, 관리비는 "관리비" 뒤처럼 항목마다 근거 자리가 정해져 있다.
  금액은 "1억 2천", "70,000원"처럼 여러 형식으로 쓰므로 그 자리의 금액 후보를 만원 단위로 모두 뽑아 비교한다.
- raw_text가 고객 메시지에 실제로 있는지 확인한다 (공백 차이는 무시). 없으면 오류로 돌려보낸다.
"""

import re
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.harness.registry import ToolContext, ToolError

M2_PER_PYEONG = 3.3058
AREA_TOLERANCE = 0.1  # 원문 면적과 비교할 때 허용 오차 (㎡ 또는 평)
SEOUL_PREFIXES = {"서울", "서울시", "서울특별시"}

# 항목별 근거 키워드(정규식). 키워드 뒤에서 다음 키워드, 줄바꿈, 쉼표 전까지(최대 SEGMENT_MAX자)를 그 항목의 자리로 본다.
FIELD_KEYWORDS = {
    "deposit_manwon": ["보증금", "전세금", "전세", "보증", r"보(?=\s*\d)"],
    "monthly_rent_manwon": ["월세", "월임대료", "임대료", "차임", r"월(?=\s*\d)"],
    "sale_price_manwon": ["매매가", "매매", "분양가"],
    "maintenance_fee_manwon": ["관리비", r"관리(?=\s*\d)"],
}
KEYWORD_PATTERN = re.compile("|".join(f"(?P<{field}>{'|'.join(words)})" for field, words in FIELD_KEYWORDS.items()))
SEGMENT_MAX = 20
# "500/50", "1억/30" (보증금/월세). "3/5층"은 제외한다.
SLASH_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?\s*억(?:\s*\d[\d,]*\s*천?)?|\d[\d,]*(?:\.\d+)?\s*천?)\s*/\s*(\d[\d,]*(?:\.\d+)?)(?![\d.]|\s*층)"
)
# "50만/월", "50/월" (월세). "1000 / 월세 55"의 "/ 월세"는 제외한다.
PER_MONTH_PATTERN = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*만?\s*원?\s*/\s*월(?!세|임대료)")
AREA_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*(㎡|m²|m2|평)")

DESCRIPTION = (
    "사용자가 붙여넣은 매물 텍스트를 구조화한 값을 검증하고 정리한다. 원문은 raw_text에 그대로 넣고, "
    "원문에 적힌 값만 추출해서 넣는다. 적혀 있지 않은 항목은 비워 둔다 (추측해서 채우지 않는다). "
    "금액은 만원 단위 숫자로 넣는다 (예: '1억 2천' -> 12000, '500/50' -> 보증금 500, 월세 50). "
    "주소는 원문에 적힌 그대로 넣는다 (구를 추측해 덧붙이지 않는다). "
    "결과로 정리된 매물 정보, 빠진 필수 항목(missing_required), 원문에서 확인되지 않은 값(unverified_fields)을 준다."
)


class AnalyzeListingInput(BaseModel):
    raw_text: str = Field(min_length=1, max_length=4000, description="사용자가 붙여넣은 매물 원문 그대로")
    address: str | None = Field(default=None, max_length=100, description="원문에 적힌 주소")
    deal_type: Literal["월세", "전세", "매매"] | None = Field(default=None, description="거래 유형")
    deposit_manwon: int | None = Field(default=None, ge=0, le=1_000_000, description="보증금 또는 전세금 (만원)")
    monthly_rent_manwon: int | None = Field(default=None, ge=0, le=10_000, description="월세 (만원)")
    sale_price_manwon: int | None = Field(default=None, ge=0, le=10_000_000, description="매매가 (만원)")
    maintenance_fee_manwon: float | None = Field(default=None, ge=0, le=1_000, description="관리비 (만원)")
    area_m2: float | None = Field(default=None, gt=0, le=1_000, description="전용면적 (㎡). 원문이 평이면 area_pyeong에 넣는다")
    area_pyeong: float | None = Field(default=None, gt=0, le=300, description="전용면적 (평)")
    floor: str | None = Field(default=None, max_length=30, description="층 (예: '3층', '3/5층', '반지하')")
    room_type: str | None = Field(default=None, max_length=30, description="방 구조 (예: '원룸', '투룸', '분리형 원룸')")
    move_in: str | None = Field(default=None, max_length=30, description="입주 가능일 (예: '즉시', '3월 초')")

    @model_validator(mode="after")
    def price_fields_match_deal_type(self) -> "AnalyzeListingInput":
        if self.deal_type in ("전세", "매매") and self.monthly_rent_manwon:
            raise ValueError(f"{self.deal_type} 매물에는 monthly_rent_manwon을 넣지 않습니다")
        if self.deal_type in ("월세", "전세") and self.sale_price_manwon is not None:
            raise ValueError(f"{self.deal_type} 매물에는 sale_price_manwon을 넣지 않습니다")
        return self


def _to_float(text: str) -> float:
    return float(text.replace(",", ""))


def money_candidates(text: str) -> set[float]:
    """원문에 나오는 금액 후보(만원 단위). 맞는 해석을 고르지 않고 가능한 해석을 모두 모은다."""
    candidates = {_to_float(n) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}
    # 1억, 2.5억, 1억 2천(만), 1억2000
    for whole, rest, thousand in re.findall(r"(\d+(?:\.\d+)?)\s*억(?:\s*(\d[\d,]*)\s*(천)?)?", text):
        extra = _to_float(rest) * (1000 if thousand else 1) if rest else 0
        candidates.add(_to_float(whole) * 10_000 + extra)
    # 5천(만)
    candidates |= {_to_float(n) * 1000 for n in re.findall(r"(\d+(?:\.\d+)?)\s*천", text)}
    # 70,000원처럼 원 단위로 쓴 금액 (만원은 위에서 이미 숫자 그대로 들어간다)
    candidates |= {_to_float(n) / 10_000 for n in re.findall(r"(\d[\d,]*)\s*원", text)}
    return candidates


def price_evidence(text: str) -> dict[str, set[float]]:
    """가격 항목별로 원문의 그 자리에 있는 금액 후보(만원)."""
    evidence: dict[str, set[float]] = {field: set() for field in FIELD_KEYWORDS}
    matches = list(KEYWORD_PATTERN.finditer(text))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        segment = re.split(r"[\n,]", text[match.end():end], maxsplit=1)[0][:SEGMENT_MAX]
        evidence[match.lastgroup] |= money_candidates(segment)
    for deposit, rent in SLASH_PATTERN.findall(text):
        evidence["deposit_manwon"] |= money_candidates(deposit)
        evidence["monthly_rent_manwon"] |= money_candidates(rent)
    for rent in PER_MONTH_PATTERN.findall(text):
        evidence["monthly_rent_manwon"] |= money_candidates(rent)
    return evidence


def area_evidence(text: str) -> tuple[set[float], set[float]]:
    """원문에서 단위가 붙은 면적 (㎡ 후보, 평 후보)."""
    m2, pyeong = set(), set()
    for number, unit in AREA_PATTERN.findall(text):
        (pyeong if unit == "평" else m2).add(_to_float(number))
    return m2, pyeong


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _near(value: float, candidates: set[float], tolerance: float) -> bool:
    return any(abs(value - c) <= tolerance for c in candidates)


def _address_in_text(address: str, text: str) -> bool:
    """주소의 단어가 (서울 표기를 빼고) 모두 원문에 있는지. 띄어쓰기 차이는 무시한다."""
    compact = _compact(text)
    return all(token in compact for token in address.split() if token not in SEOUL_PREFIXES)


def format_manwon(value: float) -> str:
    """12000 -> '1억 2,000만 원', 500 -> '500만 원', 7.5 -> '7.5만 원'"""
    eok, rest = divmod(value, 10_000)
    if not eok:
        return f"{rest:,g}만 원"
    return f"{eok:,.0f}억 {rest:,g}만 원" if rest else f"{eok:,.0f}억 원"


def _missing_required(args: AnalyzeListingInput) -> list[str]:
    missing = []
    if not args.address:
        missing.append("주소")
    if args.deal_type is None:
        missing.append("거래 유형(월세/전세/매매)")
    if args.deal_type in ("월세", "전세") and args.deposit_manwon is None:
        missing.append("보증금" if args.deal_type == "월세" else "전세금")
    if args.deal_type == "월세" and args.monthly_rent_manwon is None:
        missing.append("월세")
    if args.deal_type == "매매" and args.sale_price_manwon is None:
        missing.append("매매가")
    return missing


def _unverified(args: AnalyzeListingInput) -> list[str]:
    prices = price_evidence(args.raw_text)
    unverified = [
        field
        for field in FIELD_KEYWORDS
        if getattr(args, field) is not None and not _near(getattr(args, field), prices[field], 1e-6)
    ]
    # 면적은 원문이 ㎡든 평이든 둘 중 하나와 맞으면 된다
    text_m2, text_pyeong = area_evidence(args.raw_text)
    for field, value in (("area_m2", args.area_m2), ("area_pyeong", args.area_pyeong)):
        if value is None:
            continue
        m2, pyeong = (value, value / M2_PER_PYEONG) if field == "area_m2" else (value * M2_PER_PYEONG, value)
        if not (_near(m2, text_m2, AREA_TOLERANCE) or _near(pyeong, text_pyeong, AREA_TOLERANCE)):
            unverified.append(field)
    if args.address and not _address_in_text(args.address, args.raw_text):
        unverified.append("address")
    return unverified


def analyze_listing(args: AnalyzeListingInput, context: ToolContext) -> dict:
    raw = _compact(args.raw_text)
    if not any(raw in _compact(text) for text in context.user_texts):
        raise ToolError(
            "raw_text가 고객 메시지에 그대로 있지 않습니다. 고객이 붙여넣은 글을 고치거나 요약하지 말고 그대로 넣으세요."
        )

    area_m2 = args.area_m2 if args.area_m2 is not None else (args.area_pyeong * M2_PER_PYEONG if args.area_pyeong else None)
    area_pyeong = args.area_pyeong if args.area_pyeong is not None else (args.area_m2 / M2_PER_PYEONG if args.area_m2 else None)

    listing = {
        "address": args.address,
        "deal_type": args.deal_type,
        "deposit_manwon": args.deposit_manwon,
        "monthly_rent_manwon": args.monthly_rent_manwon,
        "sale_price_manwon": args.sale_price_manwon,
        "maintenance_fee_manwon": args.maintenance_fee_manwon,
        "area_m2": round(area_m2, 1) if area_m2 else None,
        "area_pyeong": round(area_pyeong, 1) if area_pyeong else None,
        "floor": args.floor,
        "room_type": args.room_type,
        "move_in": args.move_in,
    }
    deposit_label = {"월세": "보증금", "전세": "전세금"}.get(args.deal_type, "보증금/전세금")
    prices = {
        deposit_label: args.deposit_manwon,
        "월세": args.monthly_rent_manwon,
        "매매가": args.sale_price_manwon,
        "관리비": args.maintenance_fee_manwon,
    }
    result = {
        "listing": {key: value for key, value in listing.items() if value is not None},
        "prices_display": {label: format_manwon(value) for label, value in prices.items() if value is not None},
        "missing_required": _missing_required(args),
        "missing_optional": [
            label
            for label, value in (("관리비", args.maintenance_fee_manwon), ("면적", area_m2), ("층", args.floor))
            if value is None
        ],
        "unverified_fields": _unverified(args),
    }

    if args.deal_type in ("월세", "전세"):
        rent = args.monthly_rent_manwon or 0
        if args.maintenance_fee_manwon is not None:
            result["monthly_fixed_cost_manwon"] = rent + args.maintenance_fee_manwon
        elif args.deal_type == "월세" and args.monthly_rent_manwon is not None:
            result["monthly_fixed_cost_manwon"] = rent
            result["monthly_fixed_cost_note"] = "관리비가 적혀 있지 않아 월세만 계산함"

    if result["unverified_fields"]:
        result["unverified_note"] = "unverified_fields의 값은 원문에서 확인되지 않았다. 답변에 쓰지 말고 고객에게 확인한다."
    return result
