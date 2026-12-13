import re
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from crawler import (
    LIST_URL,
    PAPER_COLUMNS,
    REQUEST_INTERVAL,
    crawl_papers,
    get_arxiv_ids,
    load_saved_papers,
    papers_to_dataframe,
)
from summarize_paper import SUMMARY_FIELDS, summarize_paper

ROOT = Path(__file__).resolve().parent
PAPER_PATH = ROOT / "paper.csv"
SUMMARY_PATH = ROOT / "papers_with_summary.csv"
SUMMARY_LABELS = {
    "summary_one_line": "한 줄 요약",
    "summary_easy": "쉬운 설명",
    "real_world": "현실 적용",
    "limitations": "한계점",
}
STOPWORDS = {
    "a", "about", "above", "across", "after", "afterwards", "again", "against",
    "all", "almost", "alone", "along", "already", "also", "although", "always",
    "am", "among", "amongst", "amount", "an", "and", "another", "any", "anyhow",
    "anyone", "anything", "anyway", "anywhere", "are", "around", "as", "at",
    "back", "be", "became", "because", "become", "becomes", "becoming", "been",
    "before", "beforehand", "behind", "being", "below", "beside", "besides",
    "between", "beyond", "both", "bottom", "but", "by", "can", "cannot", "could",
    "did", "do", "does", "doing", "done", "down", "due", "during", "each", "eg",
    "eight", "either", "eleven", "else", "elsewhere", "empty", "enough", "etc",
    "even", "ever", "every", "everyone", "everything", "everywhere", "except",
    "few", "fifteen", "fifty", "first", "five", "for", "former", "formerly",
    "forty", "four", "from", "front", "full", "further", "get", "give", "go",
    "had", "has", "have", "he", "hence", "her", "here", "hereafter", "hereby",
    "herein", "hereupon", "hers", "herself", "him", "himself", "his", "how",
    "however", "hundred", "i", "ie", "if", "in", "inc", "indeed", "into", "is",
    "it", "its", "itself", "last", "latter", "latterly", "least", "less", "ltd",
    "many", "may", "me", "meanwhile", "might", "mine", "more", "moreover",
    "most", "mostly", "much", "must", "my", "myself", "namely", "neither",
    "never", "nevertheless", "next", "nine", "no", "nobody", "none", "noone",
    "nor", "not", "nothing", "now", "nowhere", "of", "off", "often", "on",
    "once", "one", "only", "onto", "or", "other", "others", "otherwise", "our",
    "ours", "ourselves", "out", "over", "own", "per", "perhaps", "please",
    "rather", "same", "see", "seem", "seemed", "seeming", "seems",     "several",
    "she", "should", "show", "shows", "shown", "since", "six", "sixty", "so", "some", "somehow", "someone",
    "something", "sometime", "sometimes", "somewhere", "still", "such", "take",
    "ten", "than", "that", "the", "their", "them", "themselves", "then",
    "thence", "there", "thereafter", "thereby", "therefore", "therein",
    "thereupon", "these", "they", "third", "this", "those", "though", "three",
    "through", "throughout", "thru", "thus", "to", "together", "too", "top",
    "toward", "towards", "twelve", "twenty", "two", "under", "until", "up",
    "upon", "us", "very", "via", "was", "we", "were", "what", "whatever",
    "when", "whence", "whenever", "where", "whereafter", "whereas", "whereby",
    "wherein", "whereupon", "wherever", "whether", "which", "while", "whither",
    "who", "whoever", "whole", "whom", "whose", "why", "will", "with", "within",
    "without", "would", "yet", "you", "your", "yours", "yourself", "yourselves",
    "mathcal", "mkern", "emph", "href", "http", "https", "www", "arxiv",
}


def load_papers() -> pd.DataFrame:
    if not PAPER_PATH.exists():
        return pd.DataFrame(columns=[*PAPER_COLUMNS, *SUMMARY_FIELDS])

    papers = pd.read_csv(PAPER_PATH, dtype={"arxiv_id": str})
    if SUMMARY_PATH.exists():
        summaries = pd.read_csv(SUMMARY_PATH, dtype={"arxiv_id": str})
        summary_columns = ["arxiv_id", *[field for field in SUMMARY_FIELDS if field in summaries.columns]]
        papers = papers.merge(summaries[summary_columns], on="arxiv_id", how="left")

    for field in SUMMARY_FIELDS:
        if field not in papers.columns:
            papers[field] = ""
        papers[field] = papers[field].fillna("")
    return papers


def save_summaries(papers: pd.DataFrame) -> None:
    papers.to_csv(SUMMARY_PATH, index=False)


def author_count(authors: str) -> int:
    if not isinstance(authors, str) or not authors.strip():
        return 0
    return len([name for name in authors.split(", ") if name.strip()])


def keyword_counts(papers: pd.DataFrame) -> Counter:
    counts: Counter = Counter()
    texts = papers["title"].fillna("") + " " + papers["abstract"].fillna("")
    for text in texts:
        words = re.findall(r"[a-z][a-z-]{2,}", str(text).lower())
        counts.update(word for word in words if word not in STOPWORDS)
    return counts


def paper_label(paper: pd.Series) -> str:
    title = str(paper["title"])
    if len(title) > 80:
        title = title[:80] + "…"
    return f"{paper['arxiv_id']}  {title}"


def show_summary(summary: dict) -> None:
    st.subheader(summary.get("summary_one_line", ""))
    st.markdown("**쉬운 설명**")
    st.write(summary.get("summary_easy", ""))
    left, right = st.columns(2)
    with left:
        st.markdown("**현실 적용**")
        st.write(summary.get("real_world", ""))
    with right:
        st.markdown("**한계점**")
        st.write(summary.get("limitations", ""))


def page_collect() -> None:
    st.header("논문 수집")
    st.caption("카테고리 목록에서 최신 논문을 가져와 paper.csv에 추가합니다. 이미 있는 논문은 건너뜁니다.")

    url = st.text_input("목록 주소", LIST_URL)
    count = st.number_input("가져올 최신 논문 수", min_value=1, max_value=50, value=10, step=1)
    st.caption(f"각 요청 전에 {int(REQUEST_INTERVAL)}초를 기다립니다. 새 논문이 많을수록 시간이 걸립니다.")

    if not st.button("수집 시작", type="primary"):
        return

    with st.status("목록을 가져오는 중… 요청 전 15초를 기다립니다.", expanded=True) as status:
        arxiv_ids = get_arxiv_ids(url)[: int(count)]
        status.update(label=f"목록에서 {len(arxiv_ids)}편을 확인했습니다.", state="complete")

    saved_df = load_saved_papers(str(PAPER_PATH))
    saved_ids = set(saved_df["arxiv_id"].dropna().astype(str))
    new_ids = [arxiv_id for arxiv_id in arxiv_ids if arxiv_id not in saved_ids]
    skipped = len(arxiv_ids) - len(new_ids)
    st.info(f"{len(arxiv_ids)}개 중 {skipped}개는 이미 있어서 건너뜀")

    if not new_ids:
        st.success(f"추가된 논문은 없습니다. 총 {len(saved_df)}개입니다.")
        return

    progress = st.progress(0)
    log_box = st.empty()
    logs: list[str] = []

    def on_progress(message: str) -> None:
        logs.append(message)
        log_box.code("\n".join(logs))
        matched = re.match(r"\[(\d+)/(\d+)\]", message)
        if matched:
            progress.progress(int(matched.group(1)) / int(matched.group(2)))

    papers = crawl_papers(new_ids, on_progress=on_progress)
    if not papers:
        st.warning("새로 저장할 논문이 없습니다. 요청이 실패했을 수 있습니다.")
        return

    new_df = papers_to_dataframe(papers)
    combined = new_df if saved_df.empty else pd.concat([saved_df, new_df], ignore_index=True)
    combined.to_csv(PAPER_PATH, index=False)
    progress.progress(1.0)
    st.success(f"{len(papers)}개를 추가해서 총 {len(combined)}개로 저장했습니다.")


def page_list() -> None:
    st.header("논문 목록")
    papers = load_papers()
    if papers.empty:
        st.info("아직 수집한 논문이 없습니다. 논문 수집에서 먼저 가져와 주세요.")
        return

    query = st.text_input("제목, 저자, 초록 검색")
    filtered = papers
    if query.strip():
        needle = query.strip().lower()
        mask = (
            papers["title"].fillna("").str.lower().str.contains(needle, regex=False)
            | papers["authors"].fillna("").str.lower().str.contains(needle, regex=False)
            | papers["abstract"].fillna("").str.lower().str.contains(needle, regex=False)
        )
        filtered = papers[mask]

    table_columns = [
        column
        for column in ["arxiv_id", "title", "authors", "submitted_date", "categories", "summary_one_line"]
        if column in filtered.columns
    ]
    st.dataframe(filtered[table_columns], use_container_width=True, hide_index=True)
    if filtered.empty:
        st.caption("검색 결과가 없습니다.")
        return

    labels = {paper_label(paper): paper["arxiv_id"] for _, paper in filtered.iterrows()}
    selected_label = st.selectbox("자세히 볼 논문", list(labels))
    paper = filtered[filtered["arxiv_id"] == labels[selected_label]].iloc[0]

    st.subheader(paper["title"])
    st.caption(f"{paper['authors']}  ·  {paper['submitted_date']}  ·  {paper['categories']}")
    if paper.get("pdf_url"):
        st.link_button("PDF 열기", paper["pdf_url"])
    st.markdown("**초록**")
    st.write(paper["abstract"])
    if str(paper.get("summary_one_line", "")).strip():
        st.divider()
        show_summary(paper.to_dict())


def page_summary() -> None:
    st.header("쉬운 요약")
    st.caption("Gemini가 제목과 초록을 한국어로 쉽게 설명합니다. 논문 사이에는 2초를 기다립니다.")
    papers = load_papers()
    if papers.empty:
        st.info("아직 수집한 논문이 없습니다. 논문 수집에서 먼저 가져와 주세요.")
        return

    done = int(papers["summary_one_line"].astype(str).str.strip().ne("").sum())
    st.caption(f"요약된 논문 {done}편 / 전체 {len(papers)}편")

    labels = {paper_label(paper): index for index, paper in papers.iterrows()}
    selected_label = st.selectbox("요약할 논문", list(labels))
    selected_index = labels[selected_label]
    selected = papers.loc[selected_index]

    one, all_missing = st.columns(2)
    summarize_one = one.button("이 논문 요약", type="primary")
    summarize_missing = all_missing.button("요약이 없는 논문 모두 요약")
    if str(selected.get("summary_one_line", "")).strip() and not summarize_one:
        show_summary(selected.to_dict())

    if summarize_one:
        with st.spinner("요약하는 중…"):
            summary = summarize_paper(str(selected["title"]), str(selected["abstract"]))
        for field in SUMMARY_FIELDS:
            papers.at[selected_index, field] = summary[field]
        save_summaries(papers)
        st.success("이 논문 요약을 저장했습니다.")
        show_summary(summary)

    if summarize_missing:
        pending = [
            index
            for index, paper in papers.iterrows()
            if not str(paper.get("summary_one_line", "")).strip()
        ]
        if not pending:
            st.info("모든 논문에 요약이 있습니다.")
            return

        progress = st.progress(0)
        status = st.empty()
        failed = 0
        for position, index in enumerate(pending, start=1):
            if position > 1:
                time.sleep(2)
            paper = papers.loc[index]
            status.info(f"[{position}/{len(pending)}] {paper['arxiv_id']}")
            try:
                summary = summarize_paper(str(paper["title"]), str(paper["abstract"]))
            except Exception as exc:
                failed += 1
                st.warning(f"{paper['arxiv_id']} 실패: {exc}")
            else:
                for field in SUMMARY_FIELDS:
                    papers.at[index, field] = summary[field]
                save_summaries(papers)
                status.success(f"[{position}/{len(pending)}] {summary['summary_one_line']}")
            progress.progress(position / len(pending))

        st.success(f"{len(pending) - failed}편 요약을 {SUMMARY_PATH.name}에 저장했습니다.")
        if failed:
            st.warning(f"{failed}편은 요약에 실패했습니다.")


def page_stats() -> None:
    st.header("통계")
    papers = load_papers()
    if papers.empty:
        st.info("아직 수집한 논문이 없습니다. 논문 수집에서 먼저 가져와 주세요.")
        return

    counts = papers["authors"].fillna("").map(author_count)
    keywords = keyword_counts(papers)
    top_keyword, top_count = keywords.most_common(1)[0] if keywords else ("없음", 0)

    total, average, keyword = st.columns(3)
    total.metric("총 논문 수", f"{len(papers)}편")
    average.metric("저자 수 평균", f"{counts.mean():.1f}명")
    keyword.metric("가장 많이 나온 키워드", f"{top_keyword} ({top_count}회)")

    chart = pd.DataFrame(keywords.most_common(8), columns=["키워드", "횟수"]).set_index("키워드")
    if not chart.empty:
        st.caption("제목과 초록에서 불용어를 빼고, 많이 나온 순서로 보여 줍니다.")
        st.bar_chart(chart, y="횟수", sort=False)


def main() -> None:
    st.set_page_config(page_title="arXiv 논문 도우미", layout="wide")
    page = st.navigation(
        [
            st.Page(page_collect, title="논문 수집", icon=":material/download:", url_path="collect", default=True),
            st.Page(page_list, title="논문 목록", icon=":material/article:", url_path="papers"),
            st.Page(page_summary, title="쉬운 요약", icon=":material/translate:", url_path="summary"),
            st.Page(page_stats, title="통계", icon=":material/bar_chart:", url_path="stats"),
        ]
    )
    st.sidebar.caption("최신 논문을 모으고 쉽게 읽습니다.")
    page.run()


if __name__ == "__main__":
    main()
