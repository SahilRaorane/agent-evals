"""Build the versioned test set: FinanceBench core cases + hand-written traps + a smoke subset."""

import hashlib
import json
from collections import Counter
from pathlib import Path

SELECTED = Path("data/raw/selected_questions.jsonl")
HANDWRITTEN = Path("datasets/handwritten.jsonl")
FULL = Path("datasets/finance_v1.jsonl")
SMOKE = Path("datasets/finance_smoke.jsonl")
SMOKE_PLAN = {
    "core": 6,
    "unanswerable": 2,
    "adversarial": 2,
}  # 10 cases for fast CI runs
REQUIRED = {"id", "question", "gold_answer", "gold_evidence", "slice", "tags"}


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def core_case(row: dict) -> dict:
    evidence = [
        {
            "doc_name": e.get("evidence_doc_name", row["doc_name"]),
            "page": e["evidence_page_num"],
        }
        for e in row.get("evidence", [])
    ]
    tags = [t for t in (row.get("question_type"), row.get("company")) if t]
    return {
        "id": row["financebench_id"],
        "question": row["question"],
        "gold_answer": row["answer"],
        "gold_evidence": evidence,
        "slice": "core",
        "tags": tags,
    }


def stable_order(case: dict) -> str:
    """A fixed pseudo-shuffle: same smoke set every time, no randomness involved."""
    return hashlib.sha256(case["id"].encode()).hexdigest()


def main() -> None:
    cases = [core_case(r) for r in read_jsonl(SELECTED)]
    if HANDWRITTEN.exists():
        cases += read_jsonl(HANDWRITTEN)
    else:
        print(f"note: {HANDWRITTEN} not found yet, building core cases only")

    for c in cases:
        missing = REQUIRED - c.keys()
        if missing:
            raise ValueError(f"case {c.get('id')} is missing {sorted(missing)}")
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids")

    cases.sort(key=lambda c: (c["slice"], c["id"]))
    FULL.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(FULL, cases)

    smoke = []
    for slice_name, n in SMOKE_PLAN.items():
        pool = sorted((c for c in cases if c["slice"] == slice_name), key=stable_order)
        smoke += pool[:n]
    write_jsonl(SMOKE, smoke)

    digest = hashlib.sha256(FULL.read_bytes()).hexdigest()[:12]
    print(f"{FULL}: {len(cases)} cases {dict(Counter(c['slice'] for c in cases))}")
    print(f"{SMOKE}: {len(smoke)} cases")
    print(f"dataset hash: {digest}")


if __name__ == "__main__":
    main()
