# agent-evals

**Catch quality, faithfulness and cost regressions in LangGraph/RAG agents before they merge.**

agent-evals runs a RAG agent against a fixed test set, scores every answer on
accuracy, faithfulness, latency and cost, and fails a pull request when quality
drops by a statistically significant amount. Everything runs locally on
open-weight models through [Ollama](https://ollama.com), so it costs $0 to run.

> Status: work in progress. Built in public over 7 days.

## What works today

- **One LLM layer for every provider** (`src/agent_evals/llm.py`): Ollama by
  default, switchable to Gemini, Anthropic or Azure OpenAI with one line in
  `configs/models.yaml`. It has retries with exponential backoff, timeouts, and a
  token and latency log for every call.
- **Corpus**: five public 10-K filings (3M, AMD, American Express, Boeing,
  PepsiCo) and their questions from [FinanceBench](https://github.com/patronus-ai/financebench).
- **Sample agent** (`examples/finance_agent`): a three-node LangGraph RAG agent
  (retrieve, answer, self-check) in three variants:

  | Variant | Retrieval | Chunks | Self-check | Purpose |
  | --- | --- | --- | --- | --- |
  | `baseline` | Embeddings | 5 | On | Reference point |
  | `lean` | Embeddings | 2 | Off | Cheaper and faster |
  | `hybrid` | Embeddings + BM25 keywords (reciprocal rank fusion) | 8 | On | Fixes misses on table-heavy pages |

- **Test set** (`datasets/finance_v1.jsonl`, 58 cases): 28 FinanceBench questions
  with gold answers and evidence pages, plus 30 hand-written traps:
  unanswerable questions, prompt injection, false premises, wrong years and
  calculations. Includes a 10-case smoke subset for CI, and schema tests in `tests/`.

## How the agent works

```mermaid
graph TD
    start([question]) --> retrieve
    retrieve --> answer
    answer --> check
    check --> finish([answer + citations])
```

The self-check node refuses answers its cited evidence doesn't support. In testing
it blocked an answer that quoted 3M's 2019 capex guidance for a question about 2018.

## Early findings

- Embedding-only search missed 3M's income statement for "total net sales in 2018",
  because tables with few words rank low. Adding BM25 keyword search (the `hybrid`
  variant) retrieved the right page, and the agent answered correctly: $32,765 million.
- Vocabulary gaps matter: questions say "capital expenditure", while the filing says
  "purchases of property, plant and equipment".

Day 3 and 4 measure these effects across the full test set, with statistics.

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com),
and about 16 GB of RAM (8 GB works with the 3B models).

```bash
git clone https://github.com/SahilRaorane/agent-evals.git
cd agent-evals
uv sync

ollama pull qwen2.5:7b
ollama pull nomic-embed-text

uv run python scripts/download_data.py
uv run python scripts/build_index.py
uv run python scripts/build_dataset.py

uv run python -m examples.finance_agent.ask "What was 3M's total net sales in 2018?" --variant hybrid
uv run pytest
```

## Project layout

```
src/agent_evals/        the harness (llm.py today; runner and scorers next)
examples/finance_agent/ the sample LangGraph agent under test
datasets/               versioned test cases (JSONL)
scripts/                data download, indexing, dataset build, debugging tools
configs/                model and provider settings
tests/                  dataset schema tests
docs/                   design note and build notes
```

## Tech stack

Python, uv, LangGraph, LiteLLM, Ollama, Chroma, rank-bm25, pytest, ruff, pre-commit.
Coming next: GitHub Actions, DuckDB, dbt, Streamlit.

## Credits

Questions and filings come from FinanceBench (Islam et al., 2023), licensed
CC BY-NC 4.0. The filings are downloaded at runtime and not redistributed in this repo.

## License

MIT