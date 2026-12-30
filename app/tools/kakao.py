"""카카오 로컬 API 공통 호출.

키 누락, 타임아웃, 쿼터 초과, 인증 실패를 모델이 읽고 판단할 수 있는 ToolError로 바꾼다.
키는 헤더로만 보내며 에러 메시지에 넣지 않는다.

일시적인 실패(타임아웃, 연결 오류, 5xx)는 여기서 MAX_ATTEMPTS번까지 재시도한다. 그래도 실패하면
모델이 같은 호출을 되풀이하지 않도록 이미 재시도했다고 알린다. 429, 401/403 등 다른 4xx는 재시도하지 않는다.
"""

import os
import time

import httpx

from app.harness.registry import ToolError

KAKAO_LOCAL_URL = "https://dapi.kakao.com/v2/local"
TIMEOUT_SECONDS = 5.0
MAX_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 0.5  # 재시도할 때마다 두 배로 늘린다


def _get_with_retry(url: str, params: dict, headers: dict) -> httpx.Response:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = httpx.get(url, params=params, headers=headers, timeout=TIMEOUT_SECONDS)
        except (httpx.TimeoutException, httpx.NetworkError):
            if attempt == MAX_ATTEMPTS:
                raise
        else:
            if response.status_code < 500 or attempt == MAX_ATTEMPTS:
                return response
        time.sleep(RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1))


def kakao_get(path: str, params: dict) -> dict:
    key = os.getenv("KAKAO_REST_API_KEY")
    if not key:
        raise ToolError("KAKAO_REST_API_KEY가 설정되지 않아 카카오 API를 호출할 수 없습니다. 서버 설정 문제이므로 재시도하지 마세요.")

    try:
        response = _get_with_retry(f"{KAKAO_LOCAL_URL}{path}", params, {"Authorization": f"KakaoAK {key}"})
    except httpx.TimeoutException:
        raise ToolError(
            f"카카오 API 응답 시간이 초과되었습니다({TIMEOUT_SECONDS:.0f}초, {MAX_ATTEMPTS}번 시도). "
            "지금은 다시 시도하지 말고 확인하지 못했다고 알리세요."
        )
    except httpx.NetworkError as e:
        raise ToolError(
            f"카카오 API에 연결하지 못했습니다 ({type(e).__name__}, {MAX_ATTEMPTS}번 시도). 지금은 다시 시도하지 마세요."
        )
    except httpx.HTTPError as e:
        raise ToolError(f"카카오 API 호출에 실패했습니다 ({type(e).__name__}).")

    if response.status_code == 429:
        raise ToolError("카카오 API 호출 한도를 초과했습니다. 지금은 재시도하지 마세요.")
    if response.status_code in (401, 403):
        raise ToolError("카카오 API 인증에 실패했습니다(키 확인 필요). 서버 설정 문제이므로 재시도하지 마세요.")
    if response.status_code >= 500:
        raise ToolError(f"카카오 API 서버 오류 (HTTP {response.status_code}, {MAX_ATTEMPTS}번 시도). 지금은 다시 시도하지 마세요.")
    if response.status_code >= 400:
        raise ToolError(f"카카오 API 오류 (HTTP {response.status_code}): {response.text[:200]}")

    return response.json()
