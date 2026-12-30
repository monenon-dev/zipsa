"""합성 매물 샘플(evals/synthetic_listings.json) 자체를 검사한다.

기대 입력을 analyze_listing에 넣었을 때 원문 대조를 통과하고 기대한 빠진 항목이 나오는지 본다.
샘플을 고치다 기대값과 원문이 어긋나면 여기서 잡힌다.
"""

import json
from pathlib import Path

import pytest

from app.harness.registry import ToolContext
from app.tools import build_registry

LISTINGS = json.loads((Path(__file__).parent.parent / "evals" / "synthetic_listings.json").read_text(encoding="utf-8"))["listings"]


def test_ids_unique():
    ids = [listing["id"] for listing in LISTINGS]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("listing", LISTINGS, ids=lambda listing: listing["id"])
def test_marked_synthetic(listing):
    assert listing["id"].startswith("syn-")
    assert listing["synthetic"] is True
    assert listing["text"].startswith("[합성]")


@pytest.mark.parametrize("listing", LISTINGS, ids=lambda listing: listing["id"])
def test_expected_input_matches_text(listing):
    outcome = build_registry().execute(
        "analyze_listing",
        {"raw_text": listing["text"], **listing["expected"]["input"]},
        ToolContext(user_texts=[listing["text"]]),
    )
    result = json.loads(outcome.content)

    assert not outcome.is_error, outcome.content
    assert result["unverified_fields"] == []
    assert result["missing_required"] == listing["expected"]["missing_required"]
