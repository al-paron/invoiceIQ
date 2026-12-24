import base64
import os
import time
from datetime import datetime, timezone

from openai import APIStatusError, OpenAI

BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
MODEL = os.getenv("LLM_MODEL", "deepseek-flash")

MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "4"))
RETRY_CODES = {429, 503}  # лимит запросов и временная недоступность провайдера

client = OpenAI(base_url=BASE_URL, api_key=os.getenv("LLM_API_KEY"), timeout=120)

# Тарифы DeepSeek V4.1 Flash, USD за 1 млн токенов (официальная страница цен).
# Пиковые часы: 01:00-04:00 и 06:00-10:00 UTC, Пн-Пт. Остальное время, включая выходные, - off-peak.
PRICE_TABLE = {
    "off_peak": {"cache_hit": 0.003, "cache_miss": 0.15, "output": 0.60},
    "peak":     {"cache_hit": 0.006, "cache_miss": 0.30, "output": 1.20},
}
PEAK_WEEKDAY_HOURS = {1, 2, 3, 6, 7, 8, 9}  # 01:00-04:00 и 06:00-10:00 UTC (конец часа исключён)


def is_peak_hour(moment: datetime | None = None) -> bool:
    moment = (moment or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return moment.weekday() < 5 and moment.hour in PEAK_WEEKDAY_HOURS


def price_tokens(cache_hit_tokens: int, cache_miss_tokens: int, output_tokens: int,
                  moment: datetime | None = None) -> float:
    rates = PRICE_TABLE["peak" if is_peak_hour(moment) else "off_peak"]
    return (
        cache_hit_tokens * rates["cache_hit"]
        + cache_miss_tokens * rates["cache_miss"]
        + output_tokens * rates["output"]
    ) / 1_000_000


def image_to_data_url(image: bytes, mime_type: str = "image/png") -> str:
    return f"data:{mime_type};base64,{base64.b64encode(image).decode()}"


def call_llm(system: str, user_text: str, image: bytes | None = None, temperature: float = 0.0,
             response_format: dict | None = None, max_tokens: int = 4000) -> dict:
    content = [{"type": "text", "text": user_text}]
    if image is not None:
        content.append({"type": "image_url", "image_url": {"url": image_to_data_url(image)}})

    kwargs = dict(
        model=MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
    )
    if response_format:
        kwargs["response_format"] = response_format
    if "deepseek" in BASE_URL:
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}  # иначе temperature не действует

    start = time.perf_counter()
    response = None
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(**kwargs)
            break
        except APIStatusError as error:
            last_error = error
            if error.status_code not in RETRY_CODES or attempt == MAX_RETRIES:
                raise
            wait = min(10 + 10 * attempt, 40)  # 2, 4, 8, 16, 30 секунд
            print(f"  ...{error.status_code}, попытка {attempt}/{MAX_RETRIES}, жду {wait} сек")
            time.sleep(wait)
    if response is None:
        raise last_error
    latency = time.perf_counter() - start

    usage = response.usage
    tokens_out = usage.completion_tokens if usage else 0
    tokens_in = usage.prompt_tokens if usage else 0
    # DeepSeek кладет число кэшированных токенов сюда:
    details = getattr(usage, "prompt_tokens_details", None) if usage else None
    cache_hit = getattr(details, "cached_tokens", 0) or 0
    cache_miss = max(tokens_in - cache_hit, 0)

    cost = price_tokens(cache_hit, cache_miss, tokens_out, moment=datetime.now(timezone.utc))

    return {
        "text": response.choices[0].message.content or "",
        "latency": round(latency, 2),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cache_hit_tokens": cache_hit,
        "cache_miss_tokens": cache_miss,
        "cost": cost,
    }
