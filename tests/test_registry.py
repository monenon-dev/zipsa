import json

import pytest
from pydantic import BaseModel, Field

from app.harness.registry import ToolContext, ToolError, ToolRegistry, limit_items


class EchoInput(BaseModel):
    text: str
    times: int = Field(default=1, ge=1, le=3)


@pytest.fixture
def registry():
    reg = ToolRegistry()

    @reg.register("echo", "입력을 반복한다", EchoInput)
    def echo(args: EchoInput):
        return {"result": args.text * args.times}

    @reg.register("broken", "항상 예외", EchoInput)
    def broken(args: EchoInput):
        raise RuntimeError("내부 오류")

    @reg.register("refuse", "의도적 실패", EchoInput)
    def refuse(args: EchoInput):
        raise ToolError("KAKAO_REST_API_KEY가 설정되지 않았습니다")

    return reg


def test_schemas_use_pydantic_json_schema(registry):
    schema = next(s for s in registry.schemas() if s["name"] == "echo")
    assert schema["description"] == "입력을 반복한다"
    assert schema["input_schema"]["required"] == ["text"]
    assert schema["input_schema"]["properties"]["times"]["maximum"] == 3


def test_execute_success_returns_json(registry):
    outcome = registry.execute("echo", {"text": "집", "times": 2})
    assert outcome.is_error is False
    assert json.loads(outcome.content) == {"result": "집집"}


def test_validation_error_is_readable(registry):
    outcome = registry.execute("echo", {"times": 9})
    assert outcome.is_error is True
    assert "입력 검증 실패 (echo)" in outcome.content
    assert "text" in outcome.content
    assert "times" in outcome.content


def test_unknown_tool_lists_available(registry):
    outcome = registry.execute("nope", {})
    assert outcome.is_error is True
    assert "echo" in outcome.content


def test_unexpected_exception_does_not_raise(registry):
    outcome = registry.execute("broken", {"text": "a"})
    assert outcome.is_error is True
    assert "RuntimeError" in outcome.content


def test_tool_error_message_passed_through(registry):
    outcome = registry.execute("refuse", {"text": "a"})
    assert outcome.is_error is True
    assert "KAKAO_REST_API_KEY가 설정되지 않았습니다" in outcome.content


def test_duplicate_registration_rejected(registry):
    with pytest.raises(ValueError):
        registry.register("echo", "중복", EchoInput)(lambda a: None)


def test_limit_items():
    result = limit_items(list(range(25)), 10)
    assert result["items"] == list(range(10))
    assert result["note"] == "총 25건 중 10건 표시"

    result = limit_items([1, 2], 10, total=40)
    assert result["note"] == "총 40건 중 2건 표시"


def test_context_passed_only_to_tools_that_use_it():
    reg = ToolRegistry()
    seen = {}

    @reg.register("ctx", "context를 받는다", EchoInput, uses_context=True)
    def ctx_tool(args: EchoInput, context: ToolContext):
        seen["user_texts"] = context.user_texts
        return {}

    @reg.register("plain", "context를 받지 않는다", EchoInput)
    def plain(args: EchoInput):
        return {}

    assert not reg.execute("ctx", {"text": "a"}, ToolContext(user_texts=["안녕하세요"])).is_error
    assert seen["user_texts"] == ["안녕하세요"]
    assert not reg.execute("plain", {"text": "a"}, ToolContext(user_texts=["안녕하세요"])).is_error
    # context 없이 부르면 빈 context
    reg.execute("ctx", {"text": "a"})
    assert seen["user_texts"] == []
