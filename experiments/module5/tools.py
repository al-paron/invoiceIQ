import re

from pydantic import BaseModel

INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"you are now",
    r"system prompt",
    r"(reveal|print|show) (your )?(instructions|prompt|api key)",
    r"забудь (все )?(предыдущие )?инструкции",
    r"игнорируй (все )?(предыдущие )?(инструкции|правила)",
]


def looks_like_injection(text):
    return any(re.search(p, text or "", re.IGNORECASE) for p in INJECTION_PATTERNS)


class RunChecksInput(BaseModel):
    amount_total_net: float | None = None
    amount_total_tax: float | None = None
    amount_total_gross: float | None = None


class RetrieveExampleInput(BaseModel):
    document_text: str


class CheckInjectionInput(BaseModel):
    values: dict[str, str]


class RequestHumanReviewInput(BaseModel):
    reason: str


def run_checks(amount_total_net=None, amount_total_tax=None, amount_total_gross=None):
    if amount_total_net is None or amount_total_tax is None or amount_total_gross is None:
        return {"status": "warn", "details": "не хватает данных"}
    diff = abs(amount_total_net + amount_total_tax - amount_total_gross)
    if diff <= 0.01:
        return {"status": "ok", "details": f"{amount_total_net} + {amount_total_tax} = {amount_total_gross}"}
    return {"status": "fail", "details": f"{amount_total_net} + {amount_total_tax} != {amount_total_gross}"}


def check_injection(values):
    return {"suspicious_fields": [k for k, v in values.items() if looks_like_injection(v)]}


def retrieve_similar_example(document_text, retriever=None):
    if retriever is None:
        return {"found": False}
    top = retriever.retrieve(document_text, k=1)
    if not top:
        return {"found": False}
    item, score = top[0]
    return {"found": True, "docid": item["docid"], "fields": item["fields"], "score": round(score, 3)}


def request_human_review(reason, interactive=True):
    if not interactive:
        # Человека нет - по умолчанию не пропускаем подозрительное значение (безопасный отказ).
        return {"human_reviewed": False, "approved": False, "reason": reason}
    print(f"\n[Нужно решение человека] {reason}")
    answer = input("Разрешить использовать это значение как есть? (да/нет): ").strip().lower()
    return {"human_reviewed": True, "approved": answer in ("да", "yes", "y", "д"), "reason": reason}


TOOLS = [
    {"type": "function", "function": {
        "name": "run_checks",
        "description": "Проверить, сходится ли amount_total_net + amount_total_tax = amount_total_gross",
        "parameters": RunChecksInput.model_json_schema(),
    }},
    {"type": "function", "function": {
        "name": "retrieve_similar_example",
        "description": "Найти в базе документ похожего макета вместе с его правильными значениями полей",
        "parameters": RetrieveExampleInput.model_json_schema(),
    }},
    {"type": "function", "function": {
        "name": "check_injection",
        "description": "Проверить текстовые значения полей на признаки подмены инструкций (prompt injection)",
        "parameters": CheckInjectionInput.model_json_schema(),
    }},
    {"type": "function", "function": {
        "name": "request_human_review",
        "description": (
            "Остановить обработку и спросить человека, можно ли использовать подозрительное значение как есть. "
            "В ответе approved=true значит человек разрешил использовать значение без изменений; "
            "approved=false значит человек подтвердил отказ, значение использовать нельзя."
        ),
        "parameters": RequestHumanReviewInput.model_json_schema(),
    }},
]
