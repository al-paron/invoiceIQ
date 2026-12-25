import os

from docile.dataset import Dataset

DATASET_PATH = os.getenv("DOCILE_PATH", "data/docile")

FIELD_MAP = {
    "document_id": "document_id",
    "date_issue": "date_issue",
    "vendor_name": "vendor_name",
    "customer_name": "customer_billing_name",
    "amount_total_gross": "amount_total_gross",
}


def doc_text(document, page=0):
    return " ".join(w.text for w in document.ocr.get_all_words(page) if w.text)


def doc_fields(document, page=0):
    found = {f.fieldtype: f.text for f in document.annotation.fields if f.page == page}
    return {name: found.get(docile_name) for name, docile_name in FIELD_MAP.items()}


def load_corpus(split, n):
    dataset = Dataset(split, DATASET_PATH)
    items = []
    for document in dataset[:n]:
        items.append({
            "docid": document.docid,
            "document": document,
            "text": doc_text(document),
            "cluster_id": document.annotation.cluster_id,
            "fields": doc_fields(document),
        })
    return items
