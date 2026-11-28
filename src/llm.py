"""Клиент OpenAI-совместимого API (Groq) с учётом лимитов запросов."""
import os
import time
from dataclasses import dataclass
from functools import lru_cache

import openai

from src.config import LLM_BASE_URL, SEED

# Если API просит ждать дольше, это дневной лимит: ждать бессмысленно.
MAX_WAIT_SECONDS = 180
MAX_ATTEMPTS = 8


class DailyLimitError(RuntimeError):
    """Лимит исчерпан надолго: прогон нужно продолжить позже."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    latency: float  # только успешный запрос, без пауз из-за лимитов
    prompt_tokens: int
    completion_tokens: int


@lru_cache(maxsize=1)
def _client() -> openai.OpenAI:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Не задан GROQ_API_KEY. Впишите его в файл .env")
    return openai.OpenAI(api_key=api_key, base_url=LLM_BASE_URL, max_retries=0, timeout=90)


def _retry_after(error: openai.APIStatusError, attempt: int) -> float:
    try:
        return float(error.response.headers["retry-after"]) + 1
    except (KeyError, ValueError):
        return min(2**attempt, 60)


def complete(
    model: str,
    system: str,
    user: str,
    *,
    json_mode: bool = False,
    max_tokens: int = 1500,
) -> LLMResponse:
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if "gpt-oss" in model:
        # reasoning-модель: короткое рассуждение экономит токены и время
        kwargs["reasoning_effort"] = "low"

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            started = time.perf_counter()
            response = _client().chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0,
                seed=SEED,
                max_completion_tokens=max_tokens,
                **kwargs,
            )
            latency = time.perf_counter() - started
        except openai.RateLimitError as error:
            wait = _retry_after(error, attempt)
            if wait > MAX_WAIT_SECONDS:
                raise DailyLimitError(f"{model}: {error.message}") from error
        except (openai.APIConnectionError, openai.InternalServerError):
            wait = min(2**attempt, 60)
        else:
            text = (response.choices[0].message.content or "").strip()
            if text:
                usage = response.usage
                return LLMResponse(text, latency, usage.prompt_tokens, usage.completion_tokens)
            # reasoning съел весь лимит токенов, ответа нет
            max_tokens = int(max_tokens * 1.5)
            wait = 1
        if attempt < MAX_ATTEMPTS:
            time.sleep(wait)
    raise RuntimeError(f"{model}: нет ответа после {MAX_ATTEMPTS} попыток")
