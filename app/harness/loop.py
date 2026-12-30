"""에이전트 루프.

모델 호출 → tool_use 블록 실행 → tool_result 반환을 반복하고, 모델이 도구를 더 부르지 않으면 끝낸다.
안전장치: 최대 반복 횟수, 누적 토큰 상한, 추정 비용 상한. 상한에 걸리면 사유를 담은 답변으로 종료한다.
같은 도구를 같은 입력으로 다시 부르면, 이번 요청에서 이미 실패한 호출은 실행하지 않고 바로 오류를 돌려준다.

messages(세션 대화 히스토리)는 호출 중에 직접 이어 붙인다. 어떤 경로로 끝나든
마지막 메시지가 assistant가 되도록 맞춰서 다음 사용자 메시지를 바로 붙일 수 있게 한다.
"""

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import anthropic

from app.harness import prompts
from app.harness.registry import ToolContext, ToolOutcome, ToolRegistry
from app.harness.trace import Tracer

DEFAULT_MODEL = "claude-sonnet-5-5"
# 모델에게 돌려주는 하네스 오류 문구 (고객에게 보이는 말투가 아니므로 prompts.py에 두지 않는다)
REPEATED_FAILURE = (
    "이 도구는 방금 똑같은 입력으로 실패했습니다: {error} "
    "같은 입력으로 다시 부르지 말고, 입력을 바꾸거나 고객에게 확인하세요."
)
MAX_TOKENS_PER_CALL = 16000


@dataclass
class LoopConfig:
    model: str = DEFAULT_MODEL
    max_iterations: int = 8
    max_total_tokens: int = 100_000
    max_cost_usd: float = 0.5
    # 100만 토큰당 달러. 기본값은 claude-sonnet-5-5 가격이며, 모델을 바꾸면 환경변수로 맞춘다.
    input_price_per_mtok: float = 2.0
    output_price_per_mtok: float = 10.0

    @classmethod
    def from_env(cls) -> "LoopConfig":
        return cls(
            model=os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL,
            max_iterations=int(os.getenv("AGENT_MAX_ITERATIONS") or 8),
            max_total_tokens=int(os.getenv("AGENT_MAX_TOTAL_TOKENS") or 100_000),
            max_cost_usd=float(os.getenv("AGENT_MAX_COST_USD") or 0.5),
            input_price_per_mtok=float(os.getenv("AGENT_INPUT_PRICE_PER_MTOK") or 2.0),
            output_price_per_mtok=float(os.getenv("AGENT_OUTPUT_PRICE_PER_MTOK") or 10.0),
        )

    def estimate_cost(self, usage: dict) -> float:
        return (
            usage["input_tokens"] * self.input_price_per_mtok
            + usage["output_tokens"] * self.output_price_per_mtok
        ) / 1_000_000


@dataclass
class AgentResult:
    reply: str
    # UI 디버그용 도구 호출 요약: [{name, input, is_error, ms}]
    tool_calls: list[dict] = field(default_factory=list)
    # end_turn | max_tokens | refusal | max_iterations | token_limit | cost_limit | api_error ...
    stop_reason: str = "end_turn"
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})


def _block_summary(block: Any) -> dict:
    data = block if isinstance(block, dict) else block.model_dump()
    kind = data.get("type")
    if kind == "text":
        return {"type": "text", "text": data["text"]}
    if kind == "tool_use":
        return {"type": "tool_use", "name": data["name"], "input": data["input"]}
    if kind == "tool_result":
        return {"type": "tool_result", "is_error": data.get("is_error", False), "content": data["content"]}
    return {"type": kind}


def _content_summary(content: Any) -> Any:
    if isinstance(content, str):
        return content
    return [_block_summary(b) for b in content]


def _user_texts(messages: list) -> list[str]:
    """고객이 직접 쓴 메시지만 모은다. tool_result가 든 user 메시지는 뺀다."""
    texts = []
    for message in messages:
        if message["role"] != "user":
            continue
        if isinstance(message["content"], str):
            texts.append(message["content"])
        else:
            texts += [b["text"] for b in message["content"] if isinstance(b, dict) and b.get("type") == "text"]
    return texts


def _extract_text(content: list) -> str:
    return "\n".join(b.text for b in content if b.type == "text").strip()


def _finish(messages: list, result: AgentResult) -> AgentResult:
    """모델 응답 없이 끝날 때 히스토리에 안내 문구를 assistant 메시지로 남긴다."""
    messages.append({"role": "assistant", "content": [{"type": "text", "text": result.reply}]})
    return result


def run_agent(
    client: anthropic.Anthropic,
    registry: ToolRegistry,
    tracer: Tracer,
    messages: list,
    config: LoopConfig,
    session_id: str = "",
) -> AgentResult:
    tool_calls: list[dict] = []
    usage = {"input_tokens": 0, "output_tokens": 0}
    # (도구 이름 + 입력) -> 실패 메시지. 이번 요청 안에서만 기억한다.
    failed_calls: dict[str, str] = {}

    for iteration in range(1, config.max_iterations + 1):
        started = time.perf_counter()
        try:
            response = client.messages.create(
                model=config.model,
                max_tokens=MAX_TOKENS_PER_CALL,
                system=prompts.SYSTEM_PROMPT,
                tools=registry.schemas(),
                messages=messages,
            )
        except anthropic.APIError as e:
            # SDK가 429/5xx/연결 오류는 이미 재시도한 뒤라 여기서는 실패로 처리한다.
            ms = round((time.perf_counter() - started) * 1000)
            status = getattr(e, "status_code", None)
            tracer.log(
                "model_error",
                session_id=session_id,
                iteration=iteration,
                error=f"{type(e).__name__}: {e}",
                status_code=status,
                ms=ms,
            )
            reply = prompts.ERROR_RATE_LIMIT if isinstance(e, anthropic.RateLimitError) else prompts.ERROR_API
            return _finish(messages, AgentResult(reply, tool_calls, "api_error", usage))

        ms = round((time.perf_counter() - started) * 1000)
        usage["input_tokens"] += response.usage.input_tokens
        usage["output_tokens"] += response.usage.output_tokens
        tracer.log(
            "model_call",
            session_id=session_id,
            iteration=iteration,
            model=config.model,
            input={
                "message_count": len(messages),
                "last_message": _content_summary(messages[-1]["content"]),
            },
            output={
                "stop_reason": response.stop_reason,
                "content": _content_summary(response.content),
            },
            ms=ms,
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
        )

        # thinking 블록 등을 그대로 보존해야 하므로 response.content를 가공 없이 넣는다.
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            reply = _extract_text(response.content)
            if response.stop_reason == "max_tokens":
                reply = f"{reply}\n\n{prompts.NOTE_TRUNCATED}".strip()
            elif response.stop_reason == "refusal" and not reply:
                reply = prompts.REFUSAL_FALLBACK
            return AgentResult(reply, tool_calls, response.stop_reason, usage)

        tool_results = []
        context = ToolContext(user_texts=_user_texts(messages))
        for block in response.content:
            if block.type != "tool_use":
                continue
            started = time.perf_counter()
            call_key = f"{block.name}:{json.dumps(block.input, ensure_ascii=False, sort_keys=True)}"
            repeated = call_key in failed_calls
            if repeated:
                outcome = ToolOutcome(REPEATED_FAILURE.format(error=failed_calls[call_key]), True)
            else:
                outcome = registry.execute(block.name, block.input, context)
                if outcome.is_error:
                    failed_calls[call_key] = outcome.content
            ms = round((time.perf_counter() - started) * 1000)
            tracer.log(
                "tool_call",
                session_id=session_id,
                iteration=iteration,
                tool=block.name,
                input=block.input,
                output=outcome.content,
                is_error=outcome.is_error,
                repeated_failure=repeated,
                ms=ms,
            )
            tool_calls.append({"name": block.name, "input": block.input, "is_error": outcome.is_error, "ms": ms})
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": outcome.content,
                    "is_error": outcome.is_error,
                }
            )
        # 병렬 호출된 도구 결과는 하나의 user 메시지에 모아서 돌려준다.
        messages.append({"role": "user", "content": tool_results})

        if usage["input_tokens"] + usage["output_tokens"] > config.max_total_tokens:
            reply = prompts.STOP_TOKEN_LIMIT.format(limit=config.max_total_tokens)
            tracer.log("loop_stop", session_id=session_id, reason="token_limit", usage=usage)
            return _finish(messages, AgentResult(reply, tool_calls, "token_limit", usage))

        cost = config.estimate_cost(usage)
        if cost > config.max_cost_usd:
            reply = prompts.STOP_COST_LIMIT.format(limit=config.max_cost_usd)
            tracer.log("loop_stop", session_id=session_id, reason="cost_limit", usage=usage, cost_usd=round(cost, 4))
            return _finish(messages, AgentResult(reply, tool_calls, "cost_limit", usage))

    reply = prompts.STOP_MAX_ITERATIONS.format(limit=config.max_iterations)
    tracer.log("loop_stop", session_id=session_id, reason="max_iterations", usage=usage)
    return _finish(messages, AgentResult(reply, tool_calls, "max_iterations", usage))
