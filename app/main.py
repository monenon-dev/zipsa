"""FastAPI 앱.

- POST /chat: {session_id, message}를 받아 에이전트 루프를 돌리고 {reply, tool_calls}를 돌려준다.
- 세션별 대화 히스토리는 메모리 dict에 둔다 (서버를 재시작하면 사라진다).
- web/ 폴더를 정적 파일로 서빙한다.
"""

import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.harness.loop import LoopConfig, run_agent
from app.harness.trace import Tracer
from app.tools import build_registry

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(title="zipsa")
registry = build_registry()
tracer = Tracer(ROOT_DIR / "traces")
config = LoopConfig.from_env()
sessions: dict[str, list] = {}
_client: anthropic.Anthropic | None = None


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    reply: str
    tool_calls: list[dict]


@app.post("/chat")
def chat(request: ChatRequest) -> ChatResponse:
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY가 설정되지 않았습니다. .env를 확인해 주세요.")

    messages = sessions.setdefault(request.session_id, [])
    messages.append({"role": "user", "content": request.message})
    result = run_agent(get_client(), registry, tracer, messages, config, session_id=request.session_id)
    return ChatResponse(reply=result.reply, tool_calls=result.tool_calls)


app.mount("/", StaticFiles(directory=ROOT_DIR / "web", html=True), name="web")
