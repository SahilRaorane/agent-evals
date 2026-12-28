"""Download FinanceBench questions and the 5 most-asked-about 10-K PDFs."""

import collections
import json
from pathlib import Path

import requests

REPO = "https://github.com/patronus-ai/financebench/raw/main"
RAW, PDFS = Path("data/raw"), Path("data/pdfs")
MUST_HAVE = "3M_2018_10K"


def download(url: str, dest: Path) -> None:
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    dest.write_bytes(resp.content)


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    PDFS.mkdir(parents=True, exist_ok=True)

    q_path = RAW / "financebench_open_source.jsonl"
    download(f"{REPO}/data/financebench_open_source.jsonl", q_path)
    rows = [
        json.loads(line) for line in q_path.read_text().splitlines() if line.strip()
    ]
    print(f"{len(rows)} questions downloaded")

    tenk_counts = collections.Counter(
        r["doc_name"] for r in rows if "10K" in r["doc_name"]
    )
    chosen = [name for name, _ in tenk_counts.most_common(5)]
    if MUST_HAVE not in chosen:
        chosen = [MUST_HAVE] + chosen[:4]

    for name in chosen:
        dest = PDFS / f"{name}.pdf"
        if not dest.exists():
            download(f"{REPO}/pdfs/{name}.pdf", dest)
        ok = dest.read_bytes()[:4] == b"%PDF"
        print(
            f"{name}: {dest.stat().st_size // 1024} KB {'ok' if ok else 'NOT A PDF, see troubleshooting'}"
        )

    selected = [r for r in rows if r["doc_name"] in chosen]
    (RAW / "selected_questions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in selected) + "\n"
    )
    print(f"{len(selected)} questions on the chosen filings saved for Day 2")


if __name__ == "__main__":
    main()
