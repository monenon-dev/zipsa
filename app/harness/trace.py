"""JSONL 트레이스 로거.

모델 호출과 도구 호출을 traces/YYYYMMDD.jsonl에 한 줄(JSON 객체 하나)씩 기록한다.
긴 문자열은 잘라서 저장해 로그가 원본 데이터로 부풀지 않게 한다.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

MAX_FIELD_CHARS = 1000


def _shorten(value: Any) -> Any:
    if isinstance(value, str):
        if len(value) <= MAX_FIELD_CHARS:
            return value
        return value[:MAX_FIELD_CHARS] + f"...(총 {len(value)}자)"
    if isinstance(value, dict):
        return {k: _shorten(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_shorten(v) for v in value]
    return value


class Tracer:
    def __init__(self, trace_dir: str | Path = "traces"):
        self.trace_dir = Path(trace_dir)

    def log(self, event: str, **fields: Any) -> None:
        now = datetime.now()
        record = {"ts": now.isoformat(timespec="milliseconds"), "event": event, **_shorten(fields)}
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        path = self.trace_dir / f"{now:%Y%m%d}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
