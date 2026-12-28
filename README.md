# agent-evals

**Catch quality, faithfulness and cost regressions in LangGraph/RAG agents before they merge.**

agent-evals runs a RAG agent against a fixed test set, scores every answer on
accuracy, faithfulness, latency and cost, and fails a pull request when quality
drops by a statistically significant amount. Everything runs locally on
open-weight models through [Ollama](https://ollama.com), so it costs $0 to run.

> Status: work in progress. Built in public over 7 days.

## Roadmap

- [x] Day 1: provider-agnostic LLM layer, 10-K corpus, vector index, ask script
- [ ] Day 2: LangGraph agent with two variants + test set
- [ ] Day 3: async runner, rule-based scorers
- [ ] Day 4: LLM-as-judge (calibrated against human labels) + significance tests
- [ ] Day 5: GitHub Actions gate that blocks regressions on PRs
- [ ] Day 6: DuckDB warehouse, dbt models, Streamlit dashboard
- [ ] Day 7: demo video and write-up

## What works today

- **One LLM layer for every provider** (`src/agent_evals/llm.py`): Ollama by
  default, switchable to Gemini, Anthropic or Azure OpenAI with one line in
  `configs/models.yaml`. It has retries with exponential backoff, timeouts, and a
  token and latency log for every call.
- **Corpus**: five public 10-K filings and their questions from
  [FinanceBench](https://github.com/patronus-ai/financebench).
- **Retrieval**: page-aware chunks embedded locally and stored in Chroma.
- **Ask script**: answers a question about the filings with cited chunks.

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
uv run python scripts/ask.py "What was 3M's FY2018 capital expenditure?"
```

## Tech stack

Python, uv, LangGraph, LiteLLM, Ollama, Chroma, pytest, ruff, pre-commit.
Coming next: GitHub Actions, DuckDB, dbt, Streamlit.

## Credits

Questions and filings come from FinanceBench (Islam et al., 2023), licensed
CC BY-NC 4.0. The filings are downloaded at runtime and not redistributed in this repo.

## License

MIT