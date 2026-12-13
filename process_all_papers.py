import time
from pathlib import Path

import pandas as pd

from summarize_paper import SUMMARY_FIELDS, summarize_paper

INPUT_CSV = Path(__file__).resolve().parent / "paper.csv"
OUTPUT_CSV = Path(__file__).resolve().parent / "papers_with_summary.csv"
REQUEST_INTERVAL = 2.0


def process_all_papers(
    input_path: Path = INPUT_CSV,
    output_path: Path = OUTPUT_CSV,
) -> pd.DataFrame:
    """paper.csv의 모든 논문에 한국어 요약을 붙여 저장한다."""
    papers = pd.read_csv(input_path, dtype={"arxiv_id": str})
    for field in SUMMARY_FIELDS:
        papers[field] = ""

    total = len(papers)
    failed = 0
    for position, index in enumerate(papers.index, start=1):
        if position > 1:
            time.sleep(REQUEST_INTERVAL)

        paper = papers.loc[index]
        arxiv_id = paper["arxiv_id"]
        print(f"[{position}/{total}] {arxiv_id}")
        try:
            summary = summarize_paper(str(paper["title"]), str(paper["abstract"]))
        except Exception as exc:
            failed += 1
            print(f"  실패: {exc}")
            continue

        for field in SUMMARY_FIELDS:
            papers.at[index, field] = summary[field]
        print(f"  {summary['summary_one_line']}")

    papers.to_csv(output_path, index=False)
    print(f"{total - failed}편 요약을 {output_path.name}에 저장했습니다.")
    if failed:
        print(f"{failed}편은 요약에 실패했습니다.")
    return papers


if __name__ == "__main__":
    process_all_papers()
