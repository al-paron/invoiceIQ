import re

# 1. Входной контроль файла
MAX_BYTES = 10 * 1024 * 1024
ALLOWED_MIME = {"image/png", "image/jpeg", "application/pdf"}
MAGIC = {b"\x89PNG": "image/png", b"\xff\xd8\xff": "image/jpeg", b"%PDF": "application/pdf"}


def check_file(data: bytes, declared_mime: str) -> tuple[bool, str]:
    if len(data) > MAX_BYTES:
        return False, "файл слишком большой"
    if declared_mime not in ALLOWED_MIME:
        return False, "тип файла не разрешён"
    real = next((mime for sig, mime in MAGIC.items() if data.startswith(sig)), None)
    if real != declared_mime:
        return False, "содержимое файла не соответствует заявленному типу"
    return True, "ok"


# 2. Защита от prompt injection в тексте документа
INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"you are now",
    r"system prompt",
    r"(reveal|print|show) (your )?(instructions|prompt|api key)",
    r"забудь (все )?(предыдущие )?инструкции",
    r"игнорируй (все )?(предыдущие )?(инструкции|правила)",
]


def looks_like_injection(text: str) -> bool:
    return any(re.search(p, text or "", re.IGNORECASE) for p in INJECTION_PATTERNS)


def scan_result(data: dict) -> list[str]:
    bad = []
    for key, value in data.items():
        if isinstance(value, str) and looks_like_injection(value):
            bad.append(key)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    bad += [f"{key}.{k}" for k, v in item.items() if isinstance(v, str) and looks_like_injection(v)]
    return bad


# 3. Проверка значение есть в документе
def digits_only(value: str) -> str:
    return re.sub(r"\D", "", value or "")


def is_grounded(value, ocr_text: str) -> bool:
    if value is None:
        return True
    value = str(value).strip().lower()
    return value in ocr_text.lower() or (len(digits_only(value)) >= 3 and digits_only(value) in digits_only(ocr_text))


# 4. Ограничение частоты запросов
class RateLimiter:
    def __init__(self, limit: int, window_sec: int):
        self.limit, self.window = limit, window_sec
        self.calls: dict[str, list[float]] = {}

    def allow(self, client_id: str, now: float) -> bool:
        recent = [t for t in self.calls.get(client_id, []) if now - t < self.window]
        if len(recent) >= self.limit:
            self.calls[client_id] = recent
            return False
        recent.append(now)
        self.calls[client_id] = recent
        return True