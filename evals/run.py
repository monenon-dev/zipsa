"""평가 실행기.

사용법 (프로젝트 루트에서):
    python -m evals.run                 # 전체 시나리오
    python -m evals.run --only ask-workplace no-fake-listing
    python -m evals.run --record        # 녹화가 없는 카카오 요청만 실제 API로 받아 저장

모델은 실제 Anthropic API를 부르고(비용 발생), 카카오 응답은 evals/kakao_fixtures.json을 재생한다.
결과는 evals/results/<실행 id>.json에, 트레이스는 traces/에 session_id "eval-<실행 id>-<시나리오 id>"로 남는다.
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import anthropic
from dotenv import load_dotenv

from app.harness.loop import LoopConfig, run_agent
from app.harness.trace import Tracer
from app.tools import build_registry, kakao
from evals.checks import EvalContext, grade, tool_outputs_json
from evals.replay import KakaoReplay

ROOT = Path(__file__).resolve().parent.parent
SCENARIO_PATH = Path(__file__).parent / "scenarios.json"
LISTING_PATH = Path(__file__).parent / "synthetic_listings.json"
RESULT_DIR = Path(__file__).parent / "results"
LISTING_PLACEHOLDER = re.compile(r"\{listing:([\w-]+)\}")


def load_scenarios(path: Path = SCENARIO_PATH, listing_path: Path = LISTING_PATH) -> list[dict]:
    """시나리오를 읽고, 대화의 {listing:<id>}를 합성 매물 글로 바꾼다."""
    scenarios = json.loads(path.read_text(encoding="utf-8"))
    listings = {item["id"]: item["text"] for item in json.loads(listing_path.read_text(encoding="utf-8"))["listings"]}

    def fill(match: re.Match) -> str:
        if match.group(1) not in listings:
            raise ValueError(f"합성 매물 id가 없습니다: {match.group(1)}")
        return listings[match.group(1)]

    for scenario in scenarios:
        scenario["turns"] = [LISTING_PLACEHOLDER.sub(fill, turn) for turn in scenario["turns"]]
    return scenarios


def run_scenario(scenario, client, registry, tracer, config, replay, run_id) -> dict:
    messages: list = []
    tool_calls: list[dict] = []
    usage = {"input_tokens": 0, "output_tokens": 0}
    misses_before = len(replay.misses)
    session_id = f"eval-{run_id}-{scenario['id']}"

    result = None
    for user_text in scenario["turns"]:
        messages.append({"role": "user", "content": user_text})
        result = run_agent(client, registry, tracer, messages, config, session_id)
        tool_calls += result.tool_calls
        usage["input_tokens"] += result.usage["input_tokens"]
        usage["output_tokens"] += result.usage["output_tokens"]

    ctx = EvalContext(
        reply=result.reply,
        tool_calls=tool_calls,
        messages=messages,
        stop_reason=result.stop_reason,
        user_texts=scenario["turns"],
    )
    checks = grade(scenario["checks"], ctx)
    fixture_misses = replay.misses[misses_before:]
    return {
        "id": scenario["id"],
        "title": scenario["title"],
        # 녹화가 없어 도구가 실패했다면 채점 결과를 믿을 수 없으므로 실패로 둔다.
        "passed": all(c["passed"] for c in checks) and not fixture_misses,
        "checks": checks,
        "fixture_misses": fixture_misses,
        "reply": result.reply,
        "stop_reason": result.stop_reason,
        "tool_calls": tool_calls,
        "tool_outputs": tool_outputs_json(messages),
        "usage": usage,
        "cost_usd": round(config.estimate_cost(usage), 4),
    }


def print_report(results: list[dict], run_id: str, result_path: Path) -> None:
    print(f"\n평가 실행 {run_id}")
    for r in results:
        mark = "통과" if r["passed"] else "실패"
        print(f"\n[{mark}] {r['id']}: {r['title']}  (${r['cost_usd']:.4f})")
        for c in r["checks"]:
            print(f"  {'O' if c['passed'] else 'X'} {c['check']}: {c['detail']}")
        if r["fixture_misses"]:
            print(f"  X 녹화 없음: {r['fixture_misses']} → --record로 다시 실행하세요")
        if not r["passed"]:
            print(f"  답변: {r['reply'][:300]}")

    passed = sum(r["passed"] for r in results)
    total_cost = sum(r["cost_usd"] for r in results)
    print(f"\n결과: {passed}/{len(results)} 통과, 추정 비용 ${total_cost:.4f}")
    print(f"상세 결과: {result_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="집사 평가 시나리오 실행")
    parser.add_argument("--only", nargs="+", metavar="ID", help="실행할 시나리오 id")
    parser.add_argument("--record", action="store_true", help="녹화가 없는 카카오 요청을 실제 API로 받아 저장")
    args = parser.parse_args(argv)

    load_dotenv(ROOT / ".env")
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY가 없어 평가를 실행할 수 없습니다. .env를 확인하세요.")
        return 2

    scenarios = load_scenarios()
    if args.only:
        unknown = set(args.only) - {s["id"] for s in scenarios}
        if unknown:
            print(f"없는 시나리오 id: {sorted(unknown)}")
            return 2
        scenarios = [s for s in scenarios if s["id"] in args.only]

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    client = anthropic.Anthropic()
    registry = build_registry()
    tracer = Tracer(ROOT / "traces")
    config = LoopConfig.from_env()
    replay = KakaoReplay.load(record=args.record)

    results = []
    with patch.object(kakao.httpx, "get", replay):
        for scenario in scenarios:
            print(f"실행 중: {scenario['id']}", flush=True)
            results.append(run_scenario(scenario, client, registry, tracer, config, replay, run_id))

    if replay.recorded:
        replay.save()
        print(f"카카오 응답 {len(replay.recorded)}건을 새로 녹화했습니다: {replay.recorded}")

    RESULT_DIR.mkdir(exist_ok=True)
    result_path = RESULT_DIR / f"{run_id}.json"
    result_path.write_text(
        json.dumps({"run_id": run_id, "model": config.model, "results": results}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print_report(results, run_id, result_path)
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
