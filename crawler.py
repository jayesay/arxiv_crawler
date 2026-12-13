import logging
import os
import re
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

LIST_URL = "https://arxiv.org/list/cs.AI/recent"
PAPER_URL = "https://arxiv.org/abs/2612.00001"
ABS_URL = "https://arxiv.org/abs/{arxiv_id}"
OUTPUT_CSV = "arxiv_papers.csv"
PAPER_CSV = "paper.csv"
PDF_URL = "https://arxiv.org/pdf/{arxiv_id}"
PAPER_COLUMNS = [
    "arxiv_id",
    "title",
    "authors",
    "abstract",
    "submitted_date",
    "categories",
    "pdf_url",
]
REQUEST_INTERVAL = 15.0
LOG_PATH = "crawl.log"
ARXIV_ID_PATTERN = re.compile(r"arXiv:(\d{4}\.\d{4,5})")


class PaperParseError(Exception):
    """논문 페이지에서 필요한 정보를 읽지 못했을 때 발생한다."""


def setup_logging(log_path: str = LOG_PATH) -> logging.Logger:
    logger = logging.getLogger("arxiv_crawler")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    resolved = str(Path(log_path).resolve())
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler) and handler.baseFilename == resolved:
            return logger
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    return logger


def format_remaining(seconds: float) -> str:
    total = int(seconds)
    minutes, secs = divmod(total, 60)
    if minutes:
        return f"{minutes}분 {secs}초"
    return f"{secs}초"


def _load_setting(name: str) -> str:
    """환경 변수, .env.local, Streamlit Secrets 순서로 값을 읽는다."""
    if os.environ.get(name, "").strip():
        return os.environ[name].strip().strip('"').strip("'")

    for path in (Path.cwd() / ".env.local", Path(__file__).resolve().parent / ".env.local"):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == name:
                found = value.strip().strip('"').strip("'")
                if found:
                    return found

    try:
        import streamlit as st
        from streamlit.errors import StreamlitSecretNotFoundError

        found = str(st.secrets[name]).strip()
    except (KeyError, FileNotFoundError, StreamlitSecretNotFoundError, ImportError):
        found = ""
    if found:
        return found
    raise RuntimeError(
        f"{name}을 찾지 못했습니다. 로컬은 .env.local, Streamlit 배포는 Secrets에 넣어 주세요."
    )


def _load_contact_email() -> str:
    """연락용 이메일을 환경 변수, .env.local, Streamlit Secrets에서 읽는다."""
    return _load_setting("CONTACT_EMAIL")


def _request_headers() -> dict[str, str]:
    return {"User-Agent": f"Educational Crawler (contact: {_load_contact_email()})"}


def fetch_page(url: str, session: requests.Session | None = None) -> requests.Response:
    """요청 전에 15초 기다린 뒤 페이지를 가져온다."""
    time.sleep(REQUEST_INTERVAL)
    client = session if session is not None else requests
    response = client.get(url, timeout=30, headers=_request_headers())
    response.raise_for_status()
    return response


def get_paper_title(url: str = PAPER_URL) -> str:
    """초록 페이지를 파싱해 h1.title에서 논문 제목을 추출한다."""
    response = fetch_page(url)
    soup = BeautifulSoup(response.text, "lxml")
    title = _strip_label(_text(soup.find("h1", class_="title")), "Title")
    print(title)
    return title


def get_arxiv_ids(url: str = LIST_URL) -> list[str]:
    """카테고리 목록 페이지의 dt 태그에서 arXiv ID를 수집한다."""
    response = fetch_page(url)

    soup = BeautifulSoup(response.text, "lxml")
    ids: list[str] = []
    seen: set[str] = set()

    for dt in soup.find_all("dt"):
        match = ARXIV_ID_PATTERN.search(dt.get_text(" ", strip=True))
        if match is None:
            continue
        arxiv_id = match.group(1)
        if arxiv_id in seen:
            continue
        seen.add(arxiv_id)
        ids.append(arxiv_id)

    return ids


def _text(tag) -> str:
    if tag is None:
        return ""
    return tag.get_text(" ", strip=True)


def _strip_label(text: str, label: str) -> str:
    prefix = f"{label}:"
    if text.startswith(prefix):
        return text[len(prefix) :].strip()
    return text


def _arxiv_id_from_url(url: str) -> str:
    match = re.search(r"/abs/(\d{4}\.\d{4,5})", url)
    if match is None:
        raise ValueError(f"arXiv ID를 URL에서 찾지 못했습니다: {url}")
    return match.group(1)


def _submitted_date(dateline: str) -> str:
    match = re.search(r"Submitted on (.+?)(?:\s*\(|\])", dateline)
    if match is None:
        return dateline
    return match.group(1).strip()


def _paper_from_html(html: str, url: str) -> dict:
    try:
        soup = BeautifulSoup(html, "lxml")
        title = _strip_label(_text(soup.find("h1", class_="title")), "Title")
        if not title:
            raise PaperParseError("h1.title 태그에서 제목을 찾지 못했습니다")
        arxiv_id = _arxiv_id_from_url(url)
        authors = [
            author.get_text(strip=True)
            for author in soup.select("div.authors a")
        ]
    except PaperParseError:
        raise
    except (AttributeError, TypeError, ValueError) as exc:
        raise PaperParseError(str(exc)) from exc

    return {
        "arxiv_id": arxiv_id,
        "title": title,
        "authors": authors,
        "abstract": _strip_label(
            _text(soup.find("blockquote", class_="abstract")),
            "Abstract",
        ),
        "submitted_date": _submitted_date(_text(soup.find("div", class_="dateline"))),
        "categories": _text(soup.find("span", class_="primary-subject")),
        "pdf_url": PDF_URL.format(arxiv_id=arxiv_id),
    }


def extract_paper(
    url: str = PAPER_URL,
    session: requests.Session | None = None,
) -> dict:
    """초록 페이지에서 논문 정보를 추출해 딕셔너리로 반환한다."""
    response = fetch_page(url, session)
    return _paper_from_html(response.text, url)


def crawl_papers(
    arxiv_ids: list[str],
    on_progress: Callable[[str], None] | None = None,
) -> list[dict]:
    """여러 논문을 15초 간격으로 크롤링한다. 실패한 논문은 건너뛴다."""
    logger = setup_logging()
    papers = []
    total = len(arxiv_ids)

    def report(message: str) -> None:
        print(message)
        if on_progress:
            on_progress(message)

    if total == 0:
        return papers

    with requests.Session() as session:
        for index, arxiv_id in enumerate(arxiv_ids, start=1):
            remaining = (total - index + 1) * REQUEST_INTERVAL
            report(
                f"[{index}/{total}] {arxiv_id} | 남은 시간 {format_remaining(remaining)}"
            )
            try:
                paper = extract_paper(ABS_URL.format(arxiv_id=arxiv_id), session)
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else "unknown"
                reason = f"HTTP {status}"
            except requests.RequestException as exc:
                reason = f"네트워크 오류: {exc.__class__.__name__}"
            except PaperParseError as exc:
                reason = f"파싱 오류: {exc}"
            else:
                logger.info("crawled %s", arxiv_id)
                report(f"  {paper['title']}")
                papers.append(paper)
                continue

            logger.error("failed %s %s", arxiv_id, reason)
            report(f"  건너뜀: {reason}")

    failed = total - len(papers)
    if failed:
        report(f"{total}개 중 {failed}개는 오류로 건너뜀")
    return papers


def print_paper(paper: dict) -> None:
    print(f"arxiv_id: {paper['arxiv_id']}")
    print(f"title: {paper['title']}")
    print("authors:")
    for author in paper["authors"]:
        print(f"  - {author}")
    print(f"submitted_date: {paper['submitted_date']}")
    print(f"categories: {paper['categories']}")
    print(f"pdf_url: {paper['pdf_url']}")
    print("abstract:")
    print(paper["abstract"])


def load_saved_papers(output_path: str = PAPER_CSV) -> pd.DataFrame:
    """저장된 CSV가 있으면 읽고, 없으면 빈 표를 반환한다."""
    path = Path(output_path)
    if not path.exists():
        return pd.DataFrame(columns=PAPER_COLUMNS)
    return pd.read_csv(path, dtype={"arxiv_id": str})


def papers_to_dataframe(papers: list[dict]) -> pd.DataFrame:
    rows = []
    for paper in papers:
        row = paper.copy()
        row["authors"] = ", ".join(paper["authors"])
        rows.append(row)
    return pd.DataFrame(rows, columns=PAPER_COLUMNS)


def save_papers(papers: list[dict], output_path: str = PAPER_CSV) -> pd.DataFrame:
    papers_df = papers_to_dataframe(papers)
    papers_df.to_csv(output_path, index=False)
    return papers_df


def crawl_paper(session: requests.Session, arxiv_id: str) -> dict:
    """논문 초록 페이지에서 제목, 저자, 초록 등을 수집한다."""
    response = fetch_page(ABS_URL.format(arxiv_id=arxiv_id), session)
    soup = BeautifulSoup(response.text, "lxml")

    authors = [
        author.get_text(strip=True)
        for author in soup.select("div.authors a")
    ]
    submitted = soup.find("meta", attrs={"name": "citation_date"})
    pdf_url = soup.find("meta", attrs={"name": "citation_pdf_url"})

    return {
        "arxiv_id": arxiv_id,
        "title": _strip_label(_text(soup.find("h1", class_="title")), "Title"),
        "authors": ", ".join(authors),
        "abstract": _strip_label(_text(soup.find("blockquote", class_="abstract")), "Abstract"),
        "subjects": _text(soup.find("td", class_="subjects")),
        "submitted_date": submitted.get("content", "") if submitted else "",
        "comments": _text(soup.find("td", class_="comments")),
        "pdf_url": pdf_url.get("content", "") if pdf_url else "",
    }


def main(url: str = LIST_URL, output_path: str = PAPER_CSV) -> pd.DataFrame:
    """이미 저장된 논문은 건너뛰고, 새 논문만 크롤링해 CSV에 추가한다."""
    print(f"목록 페이지를 가져옵니다. 요청 전 {int(REQUEST_INTERVAL)}초 대기합니다.")
    arxiv_ids = get_arxiv_ids(url)
    saved_df = load_saved_papers(output_path)
    saved_ids = set(saved_df["arxiv_id"].dropna().astype(str))
    new_ids = [arxiv_id for arxiv_id in arxiv_ids if arxiv_id not in saved_ids]
    skipped = len(arxiv_ids) - len(new_ids)
    print(f"{len(arxiv_ids)}개 중 {skipped}개는 이미 있어서 건너뜀")

    papers = crawl_papers(new_ids)
    if papers:
        new_df = papers_to_dataframe(papers)
        papers_df = (
            new_df
            if saved_df.empty
            else pd.concat([saved_df, new_df], ignore_index=True)
        )
        papers_df.to_csv(output_path, index=False)
    else:
        papers_df = saved_df

    if papers:
        print(f"{len(papers)}개를 추가해서 총 {len(papers_df)}개로 저장했습니다.")
    else:
        print(f"추가된 논문은 없습니다. 총 {len(papers_df)}개입니다.")
    return papers_df


if __name__ == "__main__":
    main()
