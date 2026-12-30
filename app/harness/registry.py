"""도구 레지스트리.

- 도구는 @registry.register(...) 데코레이터로 등록한다. 입력 스키마는 pydantic 모델로 정의한다.
- execute()는 절대 예외를 밖으로 던지지 않는다. 검증 실패, 알 수 없는 도구, 실행 예외는 모두
  모델이 읽고 고칠 수 있는 에러 문자열(is_error=True)로 바꿔 돌려준다.
- uses_context=True로 등록한 도구는 func(args, context)로 불린다. context는 루프가 대화 히스토리에서 만든 ToolContext다.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, ValidationError


class ToolError(Exception):
    """도구가 의도적으로 실패를 알릴 때 쓴다. 메시지는 그대로 모델에게 전달된다."""


@dataclass
class ToolContext:
    """도구가 볼 수 있는 대화 정보. 지금은 고객이 직접 쓴 메시지(텍스트)만 담는다."""

    user_texts: list[str] = field(default_factory=list)


@dataclass
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    func: Callable[..., Any]
    uses_context: bool = False


@dataclass
class ToolOutcome:
    content: str
    is_error: bool


def limit_items(items: list, limit: int, total: int | None = None) -> dict:
    """긴 결과 목록을 상위 limit개로 자르고 "총 M건 중 N건 표시"를 붙인다.

    total은 API가 알려준 전체 건수처럼 items 길이와 다를 때만 넘긴다.
    """
    shown = items[:limit]
    total = len(items) if total is None else total
    return {
        "total": total,
        "shown": len(shown),
        "note": f"총 {total}건 중 {len(shown)}건 표시",
        "items": shown,
    }


def _format_validation_error(error: ValidationError) -> str:
    parts = []
    for err in error.errors():
        loc = ".".join(str(x) for x in err["loc"]) or "(전체 입력)"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, name: str, description: str, input_model: type[BaseModel], uses_context: bool = False):
        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            if name in self._tools:
                raise ValueError(f"이미 등록된 도구 이름입니다: {name}")
            self._tools[name] = Tool(name, description, input_model, func, uses_context)
            return func

        return decorator

    def schemas(self) -> list[dict]:
        """Anthropic API의 tools 파라미터 형식으로 변환한다."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_model.model_json_schema(),
            }
            for tool in self._tools.values()
        ]

    def execute(self, name: str, raw_input: Any, context: ToolContext | None = None) -> ToolOutcome:
        tool = self._tools.get(name)
        if tool is None:
            available = ", ".join(self._tools) or "(없음)"
            return ToolOutcome(f"알 수 없는 도구입니다: '{name}'. 사용 가능한 도구: {available}", True)

        try:
            args = tool.input_model.model_validate(raw_input)
        except ValidationError as e:
            return ToolOutcome(
                f"입력 검증 실패 ({name}): {_format_validation_error(e)}. 입력을 고쳐서 다시 호출하세요.",
                True,
            )

        try:
            result = tool.func(args, context or ToolContext()) if tool.uses_context else tool.func(args)
        except ToolError as e:
            return ToolOutcome(f"도구 실행 실패 ({name}): {e}", True)
        except Exception as e:
            return ToolOutcome(f"도구 실행 중 예상치 못한 오류 ({name}): {type(e).__name__}: {e}", True)

        return ToolOutcome(json.dumps(result, ensure_ascii=False), False)
