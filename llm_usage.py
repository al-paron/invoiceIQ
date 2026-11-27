import base64
import json
import os

from openai import OpenAI

BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")  # тестировал на других настройках окружения, см отчет
MODEL = os.getenv("LLM_MODEL", "deepseek-flash")

client = OpenAI(base_url=BASE_URL, api_key=os.getenv("LLM_API_KEY"))

SYSTEM_PROMPT = """You extract data from invoices. Return ONLY a JSON object in this format:
{
  "document_id": "INV-0412",
  "date_issue": "03/04/2023",
  "vendor_name": "ACME Supplies Inc.",
  "customer_name": "Beta LLC",
  "currency": "$",
  "amount_total_net": "1,250.00",
  "amount_total_tax": "250.00",
  "amount_total_gross": "1,500.00",
  "line_items": [
    {"description": "Printer paper A4", "quantity": "10", "unit_price": "25.00", "amount": "250.00"}
  ]
}
The example shows the format only, do not copy its values.
Copy values exactly as written in the document. If a field is missing, use null."""


def extract(image: bytes, mime_type: str, temperature: float) -> dict:
    image_url = f"data:{mime_type};base64,{base64.b64encode(image).decode()}"

    response = client.chat.completions.create(
        model=MODEL,
        temperature=temperature,
        max_tokens=4000,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": "Extract the data from this invoice as JSON."},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]},
        ],
        # у deepseek в режиме рассуждений temperature не работает, поэтому его нужно выключить
        extra_body={"thinking": {"type": "disabled"}} if "deepseek" in BASE_URL else None,
    )

    return json.loads(response.choices[0].message.content or "")
