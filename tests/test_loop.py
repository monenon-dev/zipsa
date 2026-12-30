import json
from types import SimpleNamespace

import anthropic
import httpx
import pytest
from anthropic.types import TextBlock, ToolUseBlock
from pydantic import BaseModel

from app.harness.loop import LoopConfig, _user_texts, run_agent
from app.harness.registry import ToolError, ToolRegistry
from app.harness.trace import Tracer


def make_response(content, stop_reason, input_tokens=100, output_tokens=20):
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def tool_use(name, tool_input, id_="toolu_1"):
    return ToolUseBlock(type="tool_use", id=id_, name=name, input=tool_input)


def text(value):
    return TextBlock(type="text", text=value)


class FakeClient:
    """미리 정해 둔 응답(또는 예외)을 순서대로 돌려주고, 받은 요청을 기록한다."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.requests = []
        self.messages = self

    def create(self, **kwargs):
        # messages는 루프가 계속 이어 붙이므로 호출 시점 길이를 따로 기록한다.
        self.requests.append({**kwargs, "message_count": len(kwargs["messages"])})
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class PlaceInput(BaseModel):
    query: str


@pytest.fixture
def registry():
    reg = ToolRegistry()

    @reg.register("geocode", "장소 좌표 검색", PlaceInput)
    def geocode(args: PlaceInput):
        return {"name": args.query, "lat": 37.498, "lng": 127.027}

    return reg


@pytest.fixture
def tracer(tmp_path):
    return Tracer(tmp_path)


def read_trace(tmp_path):
    lines = []
    for path in tmp_path.glob("*.jsonl"):
        lines += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return lines


def test_tool_use_then_end_turn(registry, tracer, tmp_path):
    client = FakeClient(
        [
            make_response([text("확인해 보겠습니다."), tool_use("geocode", {"query": "강남역"})], "tool_use"),
            make_response([text("강남역 좌표를 찾았습니다.")], "end_turn"),
        ]
    )
    messages = [{"role": "user", "content": "강남역 어디야?"}]

    result = run_agent(client, registry, tracer, messages, LoopConfig(), session_id="s1")

    assert result.stop_reason == "end_turn"
    assert result.reply == "강남역 좌표를 찾았습니다."
    assert result.tool_calls[0]["name"] == "geocode"
    assert result.tool_calls[0]["is_error"] is False
    assert result.usage == {"input_tokens": 200, "output_tokens": 40}

    # user → assistant(tool_use) → user(tool_result) → assistant(end_turn)
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    tool_result = messages[2]["content"][0]
    assert tool_result["tool_use_id"] == "toolu_1"
    assert tool_result["is_error"] is False
    assert json.loads(tool_result["content"])["lat"] == 37.498

    # 두 번째 호출은 tool_result까지 포함한 히스토리로 나간다.
    assert client.requests[1]["message_count"] == 3
    assert client.requests[0]["tools"][0]["name"] == "geocode"

    events = [r["event"] for r in read_trace(tmp_path)]
    assert events == ["model_call", "tool_call", "model_call"]
    first = read_trace(tmp_path)[0]
    assert first["session_id"] == "s1"
    assert first["usage"] == {"input_tokens": 100, "output_tokens": 20}
    assert "ms" in first


def test_validation_error_goes_back_as_is_error(registry, tracer):
    client = FakeClient(
        [
            make_response([tool_use("geocode", {"q": "강남역"})], "tool_use"),
            make_response([text("다시 시도했습니다.")], "end_turn"),
        ]
    )
    messages = [{"role": "user", "content": "강남역"}]

    result = run_agent(client, registry, tracer, messages, LoopConfig())

    tool_result = messages[2]["content"][0]
    assert tool_result["is_error"] is True
    assert "입력 검증 실패" in tool_result["content"]
    assert result.tool_calls[0]["is_error"] is True


def test_parallel_tool_calls_return_in_one_message(registry, tracer):
    client = FakeClient(
        [
            make_response(
                [tool_use("geocode", {"query": "강남역"}, "t1"), tool_use("geocode", {"query": "역삼역"}, "t2")],
                "tool_use",
            ),
            make_response([text("두 곳 확인")], "end_turn"),
        ]
    )
    messages = [{"role": "user", "content": "강남역, 역삼역"}]

    run_agent(client, registry, tracer, messages, LoopConfig())

    assert [r["tool_use_id"] for r in messages[2]["content"]] == ["t1", "t2"]


def test_max_iterations_stops_with_reason(registry, tracer):
    client = FakeClient([make_response([tool_use("geocode", {"query": "x"})], "tool_use") for _ in range(3)])
    messages = [{"role": "user", "content": "계속"}]

    result = run_agent(client, registry, tracer, messages, LoopConfig(max_iterations=3))

    assert result.stop_reason == "max_iterations"
    assert "3회" in result.reply
    assert len(client.requests) == 3
    assert messages[-1]["role"] == "assistant"


def test_token_limit_stops(registry, tracer):
    client = FakeClient(
        [make_response([tool_use("geocode", {"query": "x"})], "tool_use", input_tokens=900, output_tokens=200)]
    )
    messages = [{"role": "user", "content": "x"}]

    result = run_agent(client, registry, tracer, messages, LoopConfig(max_total_tokens=1000))

    assert result.stop_reason == "token_limit"
    assert messages[-1]["role"] == "assistant"


def test_cost_limit_stops(registry, tracer):
    # 입력 100만 토큰 × $2 = $2 > 상한 $1
    client = FakeClient(
        [make_response([tool_use("geocode", {"query": "x"})], "tool_use", input_tokens=1_000_000, output_tokens=0)]
    )
    messages = [{"role": "user", "content": "x"}]
    config = LoopConfig(max_total_tokens=10_000_000, max_cost_usd=1.0)

    result = run_agent(client, registry, tracer, messages, config)

    assert result.stop_reason == "cost_limit"
    assert "$1.00" in result.reply
    assert messages[-1]["role"] == "assistant"


def test_max_tokens_marks_truncation(registry, tracer):
    client = FakeClient([make_response([text("답변 일부")], "max_tokens")])

    result = run_agent(client, registry, tracer, [{"role": "user", "content": "x"}], LoopConfig())

    assert result.stop_reason == "max_tokens"
    assert result.reply.startswith("답변 일부")
    assert "끊겼습니다" in result.reply


def test_api_error_does_not_raise(registry, tracer, tmp_path):
    error = anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    client = FakeClient([error])
    messages = [{"role": "user", "content": "x"}]

    result = run_agent(client, registry, tracer, messages, LoopConfig())

    assert result.stop_reason == "api_error"
    assert messages[-1]["role"] == "assistant"
    assert read_trace(tmp_path)[0]["event"] == "model_error"


def test_user_texts_exclude_tool_results():
    messages = [
        {"role": "user", "content": "강남역 근처 알려 줘"},
        {"role": "assistant", "content": [TextBlock(type="text", text="확인하겠습니다")]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "도구 결과"}]},
        {"role": "user", "content": [{"type": "text", "text": "두 번째 메시지"}]},
    ]
    assert _user_texts(messages) == ["강남역 근처 알려 줘", "두 번째 메시지"]


def test_repeated_failed_call_not_executed(tracer, tmp_path):
    reg = ToolRegistry()
    calls = []

    @reg.register("geocode", "장소 좌표 검색", PlaceInput)
    def geocode(args: PlaceInput):
        calls.append(args.query)
        raise ToolError("찾지 못했습니다")

    client = FakeClient(
        [
            make_response([tool_use("geocode", {"query": "없는곳"}, "t1")], "tool_use"),
            make_response([tool_use("geocode", {"query": "없는곳"}, "t2")], "tool_use"),
            make_response([tool_use("geocode", {"query": "다른곳"}, "t3")], "tool_use"),
            make_response([text("확인하지 못했습니다.")], "end_turn"),
        ]
    )
    messages = [{"role": "user", "content": "없는곳 찾아 줘"}]

    run_agent(client, reg, tracer, messages, LoopConfig())

    # 같은 입력의 두 번째 호출은 실행하지 않고, 입력이 다르면 다시 실행한다
    assert calls == ["없는곳", "다른곳"]
    repeated = messages[4]["content"][0]
    assert repeated["is_error"] is True
    assert "똑같은 입력" in repeated["content"] and "찾지 못했습니다" in repeated["content"]
    flags = [r["repeated_failure"] for r in read_trace(tmp_path) if r["event"] == "tool_call"]
    assert flags == [False, True, False]
