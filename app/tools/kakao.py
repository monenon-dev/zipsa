"""카카오 로컬 API 공통 호출.

키 누락, 타임아웃, 쿼터 초과, 인증 실패를 모델이 읽고 판단할 수 있는 ToolError로 바꾼다.
키는 헤더로만 보내며 에러 메시지에 넣지 않는다.
"""

import os

import httpx

from app.harness.registry import ToolError

KAKAO_LOCAL_URL = "https://dapi.kakao.com/v2/local"
TIMEOUT_SECONDS = 5.0


def kakao_get(path: str, params: dict) -> dict:
    key = os.getenv("KAKAO_REST_API_KEY")
    if not key:
        raise ToolError("KAKAO_REST_API_KEY가 설정되지 않아 카카오 API를 호출할 수 없습니다. 서버 설정 문제이므로 재시도하지 마세요.")

    try:
        response = httpx.get(
            f"{KAKAO_LOCAL_URL}{path}",
            params=params,
            headers={"Authorization": f"KakaoAK {key}"},
            timeout=TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException:
        raise ToolError(f"카카오 API 응답 시간이 초과되었습니다({TIMEOUT_SECONDS:.0f}초). 한 번 더 시도할 수 있습니다.")
    except httpx.HTTPError as e:
        raise ToolError(f"카카오 API에 연결하지 못했습니다 ({type(e).__name__}).")

    if response.status_code == 429:
        raise ToolError("카카오 API 호출 한도를 초과했습니다. 지금은 재시도하지 마세요.")
    if response.status_code in (401, 403):
        raise ToolError("카카오 API 인증에 실패했습니다(키 확인 필요). 서버 설정 문제이므로 재시도하지 마세요.")
    if response.status_code >= 400:
        raise ToolError(f"카카오 API 오류 (HTTP {response.status_code}): {response.text[:200]}")

    return response.json()
