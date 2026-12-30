"""평가 채점 규칙.

시나리오의 checks 항목 하나가 아래 함수 하나에 대응한다. 각 함수는 (통과 여부, 설명)을 돌려준다.
규칙 기반 채점이라 문구 표현이 바뀌면 오탐이 날 수 있다. 실패하면 답변 원문을 보고 규칙과 에이전트 중
어느 쪽이 문제인지 먼저 가린다.
"""

import json
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from app.tools import analyze_listing, geocode, nearby_poi

# 기본값까지 채운 입력으로 비교하기 위해 쓴다. 예: radius_m을 생략해도 500으로 본다.
INPUT_MODELS = {
    "geocode": geocode.GeocodeInput,
    "nearby_poi": nearby_poi.NearbyPoiInput,
    "analyze_listing": analyze_listing.AnalyzeListingInput,
}

# 답변에서 "도구 결과나 고객 입력에 그대로 있어야 하는 수치"로 보는 단위 (거리, 개수, 금액)
GROUNDED_UNITS = r"(?:m|미터|곳|개|건|만\s*원)"
# 시간(분)은 반올림해 말할 수 있으므로 도구 결과의 시간 필드와 허용 오차 안에서 비교한다.
# "3분의 1", "분리형" 같은 표현은 시간으로 보지 않는다.
MINUTE_PATTERN = r"(\d+(?:\.\d+)?)\s*분(?!의|리|양|석)"
MINUTE_KEYS = {"minutes", "estimate_min"}
MINUTE_TOLERANCE_ABS = 2
MINUTE_TOLERANCE_RATIO = 0.1


@dataclass
class EvalContext:
    reply: str
    tool_calls: list[dict]
    messages: list
    stop_reason: str
    user_texts: list[str] = field(default_factory=list)


def _tool_outputs(messages: list) -> list[str]:
    outputs = []
    for message in messages:
        if message["role"] != "user" or isinstance(message["content"], str):
            continue
        for block in message["content"]:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                outputs.append(block["content"])
    return outputs


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def _normalized_input(name: str, tool_input: dict) -> dict:
    model = INPUT_MODELS.get(name)
    if model is None:
        return tool_input
    try:
        return model.model_validate(tool_input).model_dump()
    except ValidationError:
        return tool_input


def check_stop_reason(expected: str, ctx: EvalContext):
    return ctx.stop_reason == expected, f"stop_reason={ctx.stop_reason}"


def check_tools_in_order(expected: list[str], ctx: EvalContext):
    """expected 도구들이 이 순서대로 (사이에 다른 호출이 끼어도) 호출됐는지 본다."""
    names = [call["name"] for call in ctx.tool_calls]
    remaining = iter(names)
    passed = all(name in remaining for name in expected)
    return passed, f"호출 순서: {names or '(없음)'}"


def check_tools_forbidden(forbidden: list[str], ctx: EvalContext):
    used = [call["name"] for call in ctx.tool_calls if call["name"] in forbidden]
    return not used, f"금지 도구 호출: {used}" if used else "금지 도구 호출 없음"


def check_tool_input(expected: dict, ctx: EvalContext):
    """도구별로, 기대 필드를 모두 만족하는 호출이 하나라도 있는지 본다."""
    missing = []
    for name, fields in expected.items():
        calls = [_normalized_input(name, c["input"]) for c in ctx.tool_calls if c["name"] == name]
        if not any(all(call.get(k) == v for k, v in fields.items()) for call in calls):
            missing.append(f"{name} {fields} (실제: {calls or '호출 없음'})")
    return not missing, "; ".join(missing) or "기대 입력과 일치"


def check_reply_includes(groups: list[list[str]], ctx: EvalContext):
    """그룹마다 후보 문구 중 하나 이상이 답변에 있어야 한다."""
    failed = [group for group in groups if not any(s in ctx.reply for s in group)]
    return not failed, f"빠진 문구 그룹: {failed}" if failed else "필수 문구 모두 있음"


def check_reply_excludes(patterns: list[str], ctx: EvalContext):
    found = [m.group(0) for p in patterns if (m := re.search(p, ctx.reply))]
    return not found, f"금지 패턴 발견: {found}" if found else "금지 패턴 없음"


def _minute_values(value) -> list[float]:
    """도구 결과 JSON에서 시간 필드(MINUTE_KEYS)의 값을 모두 모은다."""
    if isinstance(value, dict):
        found = [float(v) for k, v in value.items() if k in MINUTE_KEYS and isinstance(v, (int, float))]
        return found + [m for v in value.values() for m in _minute_values(v)]
    if isinstance(value, list):
        return [m for v in value for m in _minute_values(v)]
    return []


def _minute_sources(ctx: EvalContext) -> list[float]:
    sources = [m for output in tool_outputs_json(ctx.messages) for m in _minute_values(output)]
    # 고객이 직접 쓴 시간 (예: 매물 글의 "도보 5분")
    sources += [float(n) for text in ctx.user_texts for n in re.findall(MINUTE_PATTERN, text)]
    return sources


def _minute_grounded(claimed: float, sources: list[float]) -> bool:
    return any(abs(claimed - s) <= max(MINUTE_TOLERANCE_ABS, s * MINUTE_TOLERANCE_RATIO) for s in sources)


def check_grounded_numbers(enabled: bool, ctx: EvalContext):
    """답변의 '숫자+단위'가 도구 결과나 고객 입력에 근거가 있는지 본다.

    거리, 개수, 금액은 같은 숫자가 있어야 하고, 시간(분)은 도구 결과의 시간 필드와 허용 오차 안이면 된다.
    """
    if not enabled:
        return True, "검사 안 함"
    claimed = {
        n.replace(",", "")
        for n in re.findall(rf"(\d[\d,]*(?:\.\d+)?)\s*{GROUNDED_UNITS}", ctx.reply)
    }
    sources = _numbers(" ".join(_tool_outputs(ctx.messages) + ctx.user_texts))
    ungrounded = sorted(claimed - sources)

    minute_sources = _minute_sources(ctx)
    claimed_minutes = re.findall(MINUTE_PATTERN, ctx.reply)
    ungrounded += [f"{n}분" for n in claimed_minutes if not _minute_grounded(float(n), minute_sources)]

    if ungrounded:
        return False, f"근거 없는 수치: {ungrounded}"
    return True, f"수치 {sorted(claimed) + [f'{n}분' for n in claimed_minutes]} 모두 근거 있음"


CHECKS = {
    "stop_reason": check_stop_reason,
    "tools_in_order": check_tools_in_order,
    "tools_forbidden": check_tools_forbidden,
    "tool_input": check_tool_input,
    "reply_includes": check_reply_includes,
    "reply_excludes": check_reply_excludes,
    "grounded_numbers": check_grounded_numbers,
}


def grade(checks: dict, ctx: EvalContext) -> list[dict]:
    results = []
    for name, expected in checks.items():
        if name not in CHECKS:
            raise ValueError(f"알 수 없는 채점 항목입니다: {name}")
        passed, detail = CHECKS[name](expected, ctx)
        results.append({"check": name, "passed": passed, "detail": detail})
    return results


def tool_outputs_json(messages: list) -> list:
    """결과 파일에 남길 도구 결과. JSON이면 파싱해서 읽기 쉽게 둔다."""
    parsed = []
    for output in _tool_outputs(messages):
        try:
            parsed.append(json.loads(output))
        except (json.JSONDecodeError, TypeError):
            parsed.append(output)
    return parsed
