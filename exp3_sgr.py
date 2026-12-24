import csv
import json

import statistics

from pydantic import ValidationError

from data import load_samples, score
from llm import call_llm
from prompts import USER_TEXT, V4_DELIMITERS
from schemas import InvoiceSGR, strict_schema

N_DOCS = 10
TEMPERATURE = 0.0

SGR_PROMPT = """### РОЛЬ
Ты - оператор по вводу первичных документов в бухгалтерию.

### ЗАДАЧА
Заполни форму по документу на изображении. Поля формы идут в порядке рассуждения: сначала определи тип и
читаемость документа, затем найди цитаты-доказательства, и только потом записывай значения.

### ПРАВИЛА
- Значения переписывай в точности как в документе, не вычисляй и не исправляй.
- Записывай значение только если для него есть цитата в evidence.
- Если поля нет в документе, оставь null и добавь его имя в fields_not_found."""


def sgr_format() -> dict:
    schema = strict_schema()
    return {"type": "json_schema",
            "json_schema": {"name": "invoice_sgr", "strict": True, "schema": schema}}


def strip_markdown_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        text = text.rsplit("```", 1)[0]
    return text.strip()


def run_mode(name, prompt, response_format, samples):
    correct = total = valid = 0
    latencies, costs, audit_ok = [], [], 0
    for docid, image, truth in samples:
        try:
            result = call_llm(prompt, USER_TEXT, image, TEMPERATURE, response_format=response_format, max_tokens=3000)
        except Exception as error:
            print("  ОШИБКА API:", docid, "|", error)
            continue
        latencies.append(result["latency"])
        costs.append(result["cost"])
        answer_text = strip_markdown_fence(result["text"])
        try:
            if name == "SGR":
                obj = InvoiceSGR.model_validate_json(answer_text)
                data = obj.model_dump()
                audit_ok += bool(obj.evidence)
            else:
                data = json.loads(answer_text)
            valid += 1
        except (ValidationError, json.JSONDecodeError) as error:
            data = {}
            # делал для диагностики, что реально ответила модель, когда схема не прошла проверку
            print(f"  НЕВАЛИДНЫЙ ОТВЕТ [{name}] {docid}: {type(error).__name__}")
            print("    сырой ответ (первые 400 симв.):", result["text"][:400].replace("\n", " "))
        sc = score(data, truth)
        correct += sc["correct"]
        total += sc["total"]
    n = len(samples)
    return {
        "режим": name,
        "валидный_ответ": round(valid / n, 2),
        "точность_полей": round(correct / total, 3) if total else 0,
        "ответов_с_цитатами_для_аудита": round(audit_ok / n, 2),
        "время_сек_медиана": round(statistics.median(latencies), 2) if latencies else None,
        "цена_usd_за_страницу": round(statistics.mean(costs), 6) if costs else None,
    }


def run():
    samples = load_samples(N_DOCS)
    rows = [
        run_mode("JSON mode", V4_DELIMITERS, {"type": "json_object"}, samples),
        run_mode("SGR", SGR_PROMPT, sgr_format(), samples),
    ]
    for row in rows:
        print(row)
    with open("results/exp3_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run()
