"""평가용 카카오 로컬 API 녹화/재생.

평가는 매번 같은 결과가 나와야 회귀 테스트가 되므로, 카카오 응답을 kakao_fixtures.json에 녹화해 두고 재생한다.
httpx.get 자리에 끼워 넣어 쓰며, 도구 코드(geocode, nearby_poi)는 그대로 실행된다.

- 키: 경로 + 검색어(또는 카테고리 코드) + 반경. 좌표와 결과 수(size)는 키에서 뺀다.
  모델이 고른 후보 좌표가 조금 달라도 같은 녹화를 쓰고, size는 재생할 때 잘라서 맞춘다.
- 녹화가 없는 요청은 404 응답으로 처리해 도구가 is_error를 돌려주게 하고, misses에 남긴다.
  (연결 오류로 내면 kakao.py가 일시적 오류로 보고 재시도한다.)
- record=True면 녹화가 없는 요청만 실제 API를 불러 저장한다. 실패 응답은 저장하지 않는다.
"""

import json
from pathlib import Path

import httpx

from app.tools import kakao

FIXTURE_PATH = Path(__file__).parent / "kakao_fixtures.json"
# 주변 검색은 최대 개수로 녹화해 두고 재생할 때 요청한 size만큼 자른다.
NEARBY_MAX_SIZE = 15


def fixture_key(path: str, params: dict) -> str:
    label = params.get("query") or params.get("category_group_code")
    if "radius" in params:
        return f"{path}|{label}|r{params['radius']}"
    return f"{path}|{label}"


class KakaoReplay:
    def __init__(self, fixtures: dict, record: bool = False, live_get=httpx.get):
        self.fixtures = fixtures
        self.record = record
        self.live_get = live_get
        self.misses: list[str] = []
        self.recorded: list[str] = []

    @classmethod
    def load(cls, path: Path = FIXTURE_PATH, **kwargs) -> "KakaoReplay":
        fixtures = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return cls(fixtures, **kwargs)

    def save(self, path: Path = FIXTURE_PATH) -> None:
        path.write_text(
            json.dumps(self.fixtures, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def __call__(self, url, params=None, headers=None, timeout=None):
        path = url.removeprefix(kakao.KAKAO_LOCAL_URL)
        key = fixture_key(path, params)
        is_nearby = "radius" in params

        if key not in self.fixtures:
            if not self.record:
                self.misses.append(key)
                return httpx.Response(404, json={"msg": f"녹화되지 않은 요청: {key}"}, request=httpx.Request("GET", url))
            live_params = {**params, "size": NEARBY_MAX_SIZE} if is_nearby else params
            response = self.live_get(url, params=live_params, headers=headers, timeout=timeout)
            if response.status_code != 200:
                return response
            self.fixtures[key] = response.json()
            self.recorded.append(key)

        body = self.fixtures[key]
        if is_nearby:
            body = {**body, "documents": body["documents"][: params["size"]]}
        return httpx.Response(200, json=body, request=httpx.Request("GET", url))
