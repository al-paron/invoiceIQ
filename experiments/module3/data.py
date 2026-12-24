import io
import os
import re

from docile.dataset import Dataset

DATASET_PATH = os.getenv("DOCILE_PATH", "data/docile")
SPLIT = "val"

FIELD_MAP = {  # поле -> поле DocILE
    "document_id": "document_id",
    "date_issue": "date_issue",
    "vendor_name": "vendor_name",
    "customer_name": "customer_billing_name",
    "amount_total_gross": "amount_total_gross",
}
FIELDS = list(FIELD_MAP)


def load_samples(n: int = 10):
    dataset = Dataset(SPLIT, DATASET_PATH)
    samples = []
    for document in dataset[:n]:
        fields = {f.fieldtype: f.text for f in document.annotation.fields if f.page == 0}
        truth = {name: fields.get(docile_name) for name, docile_name in FIELD_MAP.items()}
        buf = io.BytesIO()
        document.page_image(page=0).save(buf, format="PNG")
        samples.append((document.docid, buf.getvalue(), truth))
    return samples


def norm(value) -> str:
    if value is None:
        return ""
    text = str(value).lower()
    text = re.sub(r"[\s$\u20ac\u00a3]|usd|eur", "", text)
    return text.strip()


def score(pred: dict, truth: dict) -> dict:
    correct = total = 0
    for field in FIELDS:
        expected = truth.get(field)
        if expected is None:
            continue
        total += 1
        got = pred.get(field)
        if norm(got) == norm(expected) or (norm(expected) and norm(expected) in norm(got)):
            correct += 1
    return {"correct": correct, "total": total}
