import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types

# 신규 키로 쓸 수 있는 텍스트 모델 중 가장 싸다.
# gemini-2.5-flash-lite($0.10/$0.40)는 신규 사용자에게 막혀 있다.
# 입력 100만 토큰당 $0.25, 출력 $1.50 (2026-12 공식 가격).
MODEL = "gemini-3.1-flash-lite"
SUMMARY_FIELDS = (
    "summary_one_line",
    "summary_easy",
    "real_world",
    "limitations",
)
SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "summary_one_line": {
            "type": "string",
            "description": "한국어 한 줄 요약. 공백 포함 15자 이하, 절대 20자 초과 금지. 마침표 없음.",
        },
        "summary_easy": {
            "type": "string",
            "description": "중학생도 이해하는 한국어 설명. 마침표로 끝나는 문장 3개 또는 4개.",
        },
        "real_world": {
            "type": "string",
            "description": "현실에서 쓰이는 곳. 줄바꿈으로 구분된 2줄 또는 3줄.",
        },
        "limitations": {
            "type": "string",
            "description": "연구의 한계. 줄바꿈으로 구분된 1줄 또는 2줄.",
        },
    },
    "required": list(SUMMARY_FIELDS),
}


def _load_api_key() -> str:
    from crawler import _load_setting

    return _load_setting("GEMINI_API_KEY")


def _line_count(text: str) -> int:
    return len([line for line in text.splitlines() if line.strip()])


def _sentence_count(text: str) -> int:
    parts = re.findall(r"[^.!?。]+[.!?。]", text.strip())
    return len(parts)


def _validate(summary: dict) -> list[str]:
    errors = []
    if set(summary) != set(SUMMARY_FIELDS):
        errors.append(f"필드는 {', '.join(SUMMARY_FIELDS)}만 있어야 합니다.")
        return errors

    one_line = summary["summary_one_line"].strip()
    if "\n" in one_line or one_line.endswith("."):
        errors.append("summary_one_line은 한 줄이고 마침표로 끝내지 않습니다.")
    if not one_line or len(one_line) > 20:
        errors.append(
            f"summary_one_line은 공백 포함 20자 이내여야 합니다. "
            f"지금은 {len(one_line)}자입니다: {one_line}"
        )

    easy_count = _sentence_count(summary["summary_easy"])
    if easy_count not in (3, 4):
        errors.append("summary_easy는 마침표로 끝나는 3문장 또는 4문장이어야 합니다.")

    real_world_count = _line_count(summary["real_world"])
    if real_world_count not in (2, 3):
        errors.append("real_world는 2줄 또는 3줄이어야 합니다.")

    limitation_count = _line_count(summary["limitations"])
    if limitation_count not in (1, 2):
        errors.append("limitations는 1줄 또는 2줄이어야 합니다.")
    return errors


def _build_prompt(title: str, abstract: str, errors: list[str] | None = None) -> str:
    correction = ""
    if errors:
        correction = "이전 답은 규칙을 어겼다. 같은 형식으로 다시 써라.\n" + "\n".join(
            f"- {error}" for error in errors
        )
    return f"""너는 논문 요약기다. 제목과 초록에 있는 내용만 한국어로 요약한다. 초록에 없는 사실은 만들지 않는다.

반드시 아래 네 칸만 채운다.
- summary_one_line: 논문이 한 일을 가장 짧게 말한다. 공백 포함 15자 이하로 쓴다. 20자를 넘기면 실패다. 한 줄. 마침표로 끝내지 않는다. 길면 단어를 지운다. 예시 길이만 참고하고 내용은 베끼지 않는다. 예: AI가 연구를 대신한다 (11자).
- summary_easy: 중학생이 읽을 수 있는 설명. 마침표로 끝나는 문장을 3개 또는 4개만 쓴다. 어려운 말은 바로 풀어서 설명한다.
- real_world: 이 연구가 현실에서 어디에 쓰이는지. 2줄 또는 3줄. 각 줄은 마침표로 끝나는 한 문장이고, 줄은 줄바꿈 하나로만 구분한다.
- limitations: 이 연구의 한계. 1줄 또는 2줄. 각 줄은 마침표로 끝나는 한 문장이고, 줄은 줄바꿈 하나로만 구분한다.

{correction}

제목:
{title}

초록:
{abstract}
"""


def _quota_delay(exc: Exception) -> float | None:
    text = str(exc)
    if "429" not in text and "RESOURCE_EXHAUSTED" not in text:
        return None
    match = re.search(r"retry in ([0-9.]+)s", text, re.IGNORECASE)
    if match:
        return float(match.group(1)) + 1
    match = re.search(r"retryDelay': '(\d+)s'", text)
    if match:
        return float(match.group(1)) + 1
    return 60


def _generate(client: genai.Client, prompt: str):
    config = types.GenerateContentConfig(
        temperature=0,
        response_mime_type="application/json",
        response_json_schema=SUMMARY_SCHEMA,
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.MINIMAL
        ),
    )
    last_error: Exception | None = None
    for _ in range(4):
        try:
            return client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            delay = _quota_delay(exc)
            if delay is None:
                raise
            last_error = exc
            time.sleep(delay)
    raise RuntimeError("Gemini 요청 한도를 넘었습니다. 잠시 뒤 다시 시도하세요.") from last_error


def summarize_paper(title: str, abstract: str) -> dict:
    """논문 제목과 초록을 같은 형식의 한국어 요약 딕셔너리로 바꾼다."""
    client = genai.Client(api_key=_load_api_key())
    errors: list[str] | None = None

    for _ in range(3):
        response = _generate(client, _build_prompt(title, abstract, errors))
        summary = json.loads(response.text)
        summary = {field: str(summary[field]).strip() for field in SUMMARY_FIELDS}
        errors = _validate(summary)
        if not errors:
            return summary

    raise ValueError("요약 형식이 맞지 않습니다: " + " ".join(errors))


if __name__ == "__main__":
    papers = pd.read_csv(Path(__file__).resolve().parent / "arxiv_papers.csv")
    paper = papers.iloc[0]
    result = summarize_paper(paper["title"], paper["abstract"])
    print(f"title: {paper['title']}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"summary_one_line 글자 수: {len(result['summary_one_line'])}")
