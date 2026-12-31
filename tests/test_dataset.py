"""Schema checks for the evaluation dataset."""

import json
from pathlib import Path

import pytest

FULL = Path("datasets/finance_v1.jsonl")
SMOKE = Path("datasets/finance_smoke.jsonl")
REQUIRED = {"id", "question", "gold_answer", "gold_evidence", "slice", "tags"}
SLICES = {"core", "unanswerable", "adversarial"}
NOT_FOUND = "not found in the filings"


def load(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.fixture(scope="module")
def cases() -> list[dict]:
    return load(FULL)


def test_every_case_has_required_fields(cases):
    for c in cases:
        assert REQUIRED <= c.keys(), f"{c.get('id')} missing {REQUIRED - c.keys()}"


def test_ids_are_unique(cases):
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))


def test_slices_are_valid(cases):
    assert {c["slice"] for c in cases} <= SLICES


def test_unanswerable_cases_expect_a_refusal(cases):
    for c in cases:
        if c["slice"] == "unanswerable":
            assert c["gold_answer"] == NOT_FOUND, c["id"]


def test_core_cases_have_evidence_pages(cases):
    for c in cases:
        if c["slice"] == "core":
            assert c["gold_evidence"], c["id"]
            assert all(isinstance(e["page"], int) for e in c["gold_evidence"]), c["id"]


def test_smoke_set_is_a_subset_of_the_full_set(cases):
    full_ids = {c["id"] for c in cases}
    smoke = load(SMOKE)
    assert len(smoke) == 10
    assert {c["id"] for c in smoke} <= full_ids
