"""Every LLM call goes through here: provider switch, retries, timing, token logging."""

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import litellm
import yaml
from dotenv import load_dotenv
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

load_dotenv()  # reads .env into environment variables
CONFIG_PATH = Path(os.getenv("MODELS_CONFIG", "configs/models.yaml"))
LOG_PATH = Path("results/llm_calls.jsonl")


def _load_settings() -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    provider = os.getenv(
        "LLM_PROVIDER", cfg["provider"]
    )  # env var can override the file
    settings = cfg["providers"][provider]
    key_env = settings.get("key_env")
    if key_env and not os.getenv(key_env):
        raise RuntimeError(f"{key_env} is not set. Put it in .env, never in code.")
    return {"provider": provider, **settings}


SETTINGS = _load_settings()


@dataclass
class LLMResult:
    text: str
    model: str
    tokens_in: int
    tokens_out: int
    latency_s: float


# Errors worth retrying: rate limits, timeouts, server hiccups. Bad requests are not retried.
RETRYABLE = (
    litellm.RateLimitError,
    litellm.Timeout,
    litellm.APIConnectionError,
    litellm.ServiceUnavailableError,
    litellm.InternalServerError,
)


@retry(
    retry=retry_if_exception_type(RETRYABLE),
    wait=wait_exponential(min=1, max=30),  # 1s, 2s, 4s ... up to 30s
    stop=stop_after_attempt(5),
    reraise=True,
)
def _completion(**kwargs):
    return litellm.completion(**kwargs)


def _base_kwargs(model_key: str) -> dict:
    kwargs = {"model": SETTINGS[model_key]}
    if SETTINGS.get("api_base"):
        kwargs["api_base"] = SETTINGS["api_base"]
    return kwargs


def _log(record: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(record) + "\n")


def chat(
    messages, role="agent", temperature=0.0, json_mode=False, timeout=180
) -> LLMResult:
    """role is 'agent' or 'judge'; it picks the model from the config."""
    kwargs = _base_kwargs(f"{role}_model")
    kwargs.update(messages=messages, temperature=temperature, timeout=timeout)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    start = time.perf_counter()
    resp = _completion(**kwargs)
    latency = round(time.perf_counter() - start, 3)

    result = LLMResult(
        text=resp.choices[0].message.content,
        model=kwargs["model"],
        tokens_in=resp.usage.prompt_tokens,
        tokens_out=resp.usage.completion_tokens,
        latency_s=latency,
    )
    log = asdict(result)
    log.pop("text")  # log the numbers, not the content
    _log({"ts": time.time(), "kind": "chat", "role": role, **log})
    return result


def embed(texts: list[str]) -> list[list[float]]:
    kwargs = _base_kwargs("embed_model")
    resp = litellm.embedding(input=texts, **kwargs)
    return [item["embedding"] for item in resp.data]
