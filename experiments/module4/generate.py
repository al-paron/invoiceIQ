import base64
import io
import json
import os

from openai import OpenAI

from corpus import doc_text, load_corpus
from retriever import Retriever

BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
MODEL = os.getenv("LLM_MODEL", "deepseek-flash")
client = OpenAI(base_url=BASE_URL, api_key=os.getenv("LLM_API_KEY"))

SYSTEM_PROMPT = """Extract document_id, date_issue, vendor_name, customer_name, amount_total_gross from the invoice image.
Copy values exactly as written. Use null if a field is missing.
Return ONLY a JSON object with these five keys."""


def image_url(document, page=0):
    buf = io.BytesIO()
    document.page_image(page=page).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def few_shot_block(example):
    return [
        {"type": "text", "text": "Example document:"},
        {"type": "image_url", "image_url": {"url": image_url(example["document"])}},
        {"type": "text", "text": "Example correct JSON:\n" + json.dumps(example["fields"], ensure_ascii=False)},
    ]


def generate(query_document, example=None):
    content = few_shot_block(example) if example else []
    content += [
        {"type": "text", "text": "Now extract data from this document:"},
        {"type": "image_url", "image_url": {"url": image_url(query_document)}},
    ]
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}],
        extra_body={"thinking": {"type": "disabled"}} if "deepseek" in BASE_URL else None,
    )
    return json.loads(response.choices[0].message.content or "{}")


if __name__ == "__main__":
    from docile.dataset import Dataset

    corpus = load_corpus("train", int(os.getenv("N_INDEX", 500)))
    retriever = Retriever(corpus)

    query_dataset = Dataset("val", os.getenv("DOCILE_PATH", "data/docile"))
    query_document = query_dataset[0]
    top = retriever.retrieve(doc_text(query_document), k=1)
    example = top[0][0] if top else None

    result = generate(query_document, example)
    print("retrieved example docid:", example["docid"] if example else None)
    print("result:", result)
