from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: Literal["document_id", "date_issue", "vendor_name", "customer_name", "amount_total_gross"]
    quote: str = Field(description="Дословная цитата из документа, где виден этот факт")


class LineItemSGR(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str | None
    quantity: str | None
    unit_price: str | None
    amount: str | None


class InvoiceSGR(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Шаг 1. Классификация: о чем документ и можно ли его обрабатывать
    document_type: Literal["invoice", "purchase_order", "other"] = Field(
        description="Тип документа. Если это не счёт и не заказ, укажи other")
    is_readable: bool = Field(description="Достаточно ли чёткий скан, чтобы уверенно читать цифры")

    # Шаг 2. Поиск доказательств, ДО того как значения будут записаны
    evidence: list[Evidence] = Field(description="Цитаты из документа для каждого найденного поля")

    # Шаг 3. Значения (только то, что подтверждено цитатами)
    document_id: str | None
    date_issue: str | None
    vendor_name: str | None = Field(description="Организация, выставившая документ")
    customer_name: str | None = Field(description="Организация, которой выставлен документ")
    amount_total_gross: str | None = Field(description="Итоговая сумма к оплате, как в документе")
    line_items: list[LineItemSGR]

    # Шаг 4. Самопроверка для аудита
    fields_not_found: list[str] = Field(description="Имена полей, которых нет в документе")
    confidence: Literal["high", "medium", "low"] = Field(description="Уверенность в результате в целом")
    notes: str = Field(description="Одна фраза: что было неясно или сомнительно (или пустая строка)")


def strict_schema() -> dict:
    schema = InvoiceSGR.model_json_schema()

    def fix(node):
        if isinstance(node, dict):
            if "properties" in node:
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
            for value in node.values():
                fix(value)
        elif isinstance(node, list):
            for value in node:
                fix(value)

    fix(schema)
    return schema
