import json

import pytest

from app.harness.registry import ToolContext
from app.tools import build_registry
from app.tools.analyze_listing import format_manwon, money_candidates, price_evidence

# 테스트용 합성 매물 문구 (실제 매물 아님)
WOLSE_TEXT = "[합성] 서울 마포구 망원동 123-4 분리형 원룸 보증금 1000 / 월세 55, 관리비 7만원, 전용 23.1㎡, 3/5층, 즉시 입주"


@pytest.fixture
def registry():
    return build_registry()


def run(registry, tool_input, user_texts=None):
    # 기본은 raw_text를 고객이 그대로 붙여넣은 경우
    context = ToolContext(user_texts=[tool_input.get("raw_text", "")] if user_texts is None else user_texts)
    outcome = registry.execute("analyze_listing", tool_input, context)
    return outcome.is_error, (outcome.content if outcome.is_error else json.loads(outcome.content))


@pytest.mark.parametrize(
    "text, value",
    [
        ("전세 1억 2천", 12000),
        ("전세 1억2000", 12000),
        ("매매 2.5억", 25000),
        ("보증금 5천", 5000),
        ("500/50", 500),
        ("500/50", 50),
        ("관리비 70,000원", 7),
        ("보증금 1,000만원", 1000),
    ],
)
def test_money_candidates(text, value):
    assert value in money_candidates(text)


def test_format_manwon():
    assert format_manwon(12000) == "1억 2,000만 원"
    assert format_manwon(20000) == "2억 원"
    assert format_manwon(500) == "500만 원"
    assert format_manwon(7.5) == "7.5만 원"


def test_full_wolse_listing(registry):
    is_error, result = run(registry, {
        "raw_text": WOLSE_TEXT,
        "address": "서울 마포구 망원동 123-4",
        "deal_type": "월세",
        "deposit_manwon": 1000,
        "monthly_rent_manwon": 55,
        "maintenance_fee_manwon": 7,
        "area_m2": 23.1,
        "floor": "3/5층",
        "room_type": "분리형 원룸",
        "move_in": "즉시",
    })

    assert not is_error
    assert result["missing_required"] == []
    assert result["missing_optional"] == []
    assert result["unverified_fields"] == []
    assert "unverified_note" not in result
    assert result["monthly_fixed_cost_manwon"] == 62
    assert result["listing"]["area_pyeong"] == 7.0
    assert result["prices_display"] == {"보증금": "1,000만 원", "월세": "55만 원", "관리비": "7만 원"}


def test_missing_address_and_rent(registry):
    is_error, result = run(registry, {
        "raw_text": "[합성] 망원역 근처 원룸 보증금 1000 급매",
        "deal_type": "월세",
        "deposit_manwon": 1000,
    })

    assert not is_error
    assert result["missing_required"] == ["주소", "월세"]
    assert "monthly_fixed_cost_manwon" not in result


def test_missing_deal_type(registry):
    _, result = run(registry, {"raw_text": "[합성] 망원동 123-4 원룸", "address": "망원동 123-4"})
    assert result["missing_required"] == ["거래 유형(월세/전세/매매)"]


def test_unverified_values_flagged(registry):
    # 원문에 없는 월세 값과, 원문에 없는 '강남구'를 덧붙인 주소
    _, result = run(registry, {
        "raw_text": "[합성] 신사동 12-3 원룸 보증금 500",
        "address": "강남구 신사동 12-3",
        "deal_type": "월세",
        "deposit_manwon": 500,
        "monthly_rent_manwon": 60,
    })

    assert result["unverified_fields"] == ["monthly_rent_manwon", "address"]
    assert "unverified_note" in result


def test_seoul_prefix_and_spacing_allowed(registry):
    _, result = run(registry, {
        "raw_text": "[합성] 마포구망원동 123-4 전세 1억 2천",
        "address": "서울특별시 마포구 망원동 123-4",
        "deal_type": "전세",
        "deposit_manwon": 12000,
    })

    assert result["unverified_fields"] == []
    assert result["prices_display"] == {"전세금": "1억 2,000만 원"}
    assert result["missing_optional"] == ["관리비", "면적", "층"]


def test_area_from_pyeong_in_text(registry):
    # 원문은 평인데 모델이 ㎡로 바꿔 넣은 경우도 원문과 맞는 것으로 본다
    _, result = run(registry, {"raw_text": "[합성] 원룸 8평", "area_m2": 26.4})
    assert "area_m2" not in result["unverified_fields"]
    assert result["listing"]["area_pyeong"] == 8.0

    _, result = run(registry, {"raw_text": "[합성] 원룸 8평", "area_m2": 33.0})
    assert "area_m2" in result["unverified_fields"]


def test_wolse_without_maintenance_fee(registry):
    _, result = run(registry, {"raw_text": "[합성] 500/50", "deal_type": "월세", "deposit_manwon": 500, "monthly_rent_manwon": 50})
    assert result["monthly_fixed_cost_manwon"] == 50
    assert "관리비" in result["monthly_fixed_cost_note"]


def test_jeonse_with_rent_rejected(registry):
    is_error, content = run(registry, {"raw_text": "[합성] 전세 2억", "deal_type": "전세", "deposit_manwon": 20000, "monthly_rent_manwon": 10})
    assert is_error
    assert "monthly_rent_manwon" in content


def test_raw_text_required(registry):
    is_error, content = run(registry, {"address": "망원동 123-4"})
    assert is_error
    assert "raw_text" in content


# --- 항목별 근거 자리 ---


def test_price_evidence_by_field():
    evidence = price_evidence("[합성] 보증금 1000 / 월세 55, 관리비 7만원")
    assert evidence["deposit_manwon"] == {1000}
    assert evidence["monthly_rent_manwon"] == {55}
    assert 7 in evidence["maintenance_fee_manwon"]


def test_price_evidence_slash_and_floor():
    evidence = price_evidence("[합성] 500/50 3/5층")
    assert evidence["deposit_manwon"] == {500}
    assert evidence["monthly_rent_manwon"] == {50}


def test_number_elsewhere_does_not_verify(registry):
    # 지어낸 월세 60이 원문의 '60㎡'와 숫자만 같은 경우
    _, result = run(registry, {
        "raw_text": "[합성] 마포구 망원동 12-3 보증금 500 월세 문의, 60㎡",
        "deal_type": "월세",
        "deposit_manwon": 500,
        "monthly_rent_manwon": 60,
        "area_m2": 60,
    })
    assert result["unverified_fields"] == ["monthly_rent_manwon"]


def test_swapped_deposit_and_rent_flagged(registry):
    _, result = run(registry, {
        "raw_text": "[합성] 보증금 1000 / 월세 55",
        "deal_type": "월세",
        "deposit_manwon": 55,
        "monthly_rent_manwon": 1000,
    })
    assert result["unverified_fields"] == ["deposit_manwon", "monthly_rent_manwon"]


@pytest.mark.parametrize(
    "text, field, value",
    [
        ("[합성] 임대료 50", "monthly_rent_manwon", 50),
        ("[합성] 월임대료 50만원", "monthly_rent_manwon", 50),
        ("[합성] 보증금 500, 50만/월", "monthly_rent_manwon", 50),
        ("[합성] 보1000 월55", "deposit_manwon", 1000),
        ("[합성] 보1000 월55", "monthly_rent_manwon", 55),
        ("[합성] 관리 7", "maintenance_fee_manwon", 7),
    ],
)
def test_price_evidence_variants(text, field, value):
    assert value in price_evidence(text)[field]


def test_keyword_needs_number_right_after():
    # '보'와 '관리'는 숫자가 바로 붙을 때만 키워드로 본다
    evidence = price_evidence("[합성] 보안 좋음 300, 관리 잘 됨 7")
    assert evidence["deposit_manwon"] == set()
    assert evidence["maintenance_fee_manwon"] == set()


def test_rent_written_as_wol(registry):
    _, result = run(registry, {"raw_text": "[합성] 보증 300 월 45 3월 입주", "deal_type": "월세", "deposit_manwon": 300, "monthly_rent_manwon": 45})
    assert result["unverified_fields"] == []


# --- raw_text가 고객 메시지에 있는지 ---


def test_raw_text_must_be_in_user_message(registry):
    is_error, content = run(
        registry,
        {"raw_text": "[합성] 보증금 500 / 월세 40", "deal_type": "월세", "deposit_manwon": 500, "monthly_rent_manwon": 40},
        user_texts=["[합성] 보증금 500 / 월세 문의\n\n이 매물 봐 주세요"],
    )
    assert is_error
    assert "그대로" in content


def test_raw_text_part_of_message_with_spacing_changes(registry):
    is_error, _ = run(
        registry,
        {"raw_text": "[합성] 보증금 500 월세 40", "deal_type": "월세", "deposit_manwon": 500, "monthly_rent_manwon": 40},
        user_texts=["이 매물 어때요?\n[합성] 보증금 500\n월세 40\n감사합니다"],
    )
    assert not is_error


def test_no_context_rejected(registry):
    outcome = registry.execute("analyze_listing", {"raw_text": "[합성] 전세 2억"})
    assert outcome.is_error
