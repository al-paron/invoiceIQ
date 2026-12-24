import csv
import io
import os
import time
from datetime import datetime

from docile.dataset import Dataset

from llm_usage import extract

DATASET_PATH = os.getenv("DOCILE_PATH", "data/docile")  # куда распакован annotated-trainval
SPLIT = "val"            # val: ответы для test закрыты
N_DOCS = 10              # сколько документов брать за один прогон
TEMPERATURE = 0.0
RESULTS_DIR = "eval_results"

# поля схемы как в разметке DocILE
FIELD_MAP = {
    "document_id": "document_id",
    "date_issue": "date_issue",
    "vendor_name": "vendor_name",
    "customer_name": "customer_billing_name",
    "currency": "currency_code_amount_due",
    "amount_total_net": "amount_total_net",
    "amount_total_tax": "amount_total_tax",
    "amount_total_gross": "amount_total_gross",
}
LINE_ITEM_FIELD_MAP = {
    "description": "line_item_description",
    "quantity": "line_item_quantity",
    "unit_price": "line_item_unit_price_gross",
    "amount": "line_item_amount_gross",
}


def ground_truth(document, page: int) -> dict:
    fields = {f.fieldtype: f.text for f in document.annotation.fields if f.page == page}
    gt = {our_name: fields.get(docile_name) for our_name, docile_name in FIELD_MAP.items()}

    line_items: dict[int, dict] = {}
    for f in document.annotation.li_fields:
        if f.page != page or f.line_item_id is None:
            continue
        for our_name, docile_name in LINE_ITEM_FIELD_MAP.items():
            if f.fieldtype == docile_name:
                line_items.setdefault(f.line_item_id, {})[our_name] = f.text

    gt["line_items"] = [line_items[i] for i in sorted(line_items)]
    return gt


def page_to_png_bytes(document, page: int) -> bytes:
    image = document.page_image(page=page)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    dataset = Dataset(SPLIT, DATASET_PATH)
    sample = dataset[:N_DOCS]

    rows = []
    for document in sample:
        page = 0  # для прототипа только первая страница документа
        print(f"-> {document.docid}")

        start = time.perf_counter()
        try:
            result = extract(page_to_png_bytes(document, page), "image/png", TEMPERATURE)
        except Exception as error:
            result = {"error": str(error)}
        latency = round(time.perf_counter() - start, 2)

        rows.append({
            "запрос": document.docid,
            "результат": result,
            "эталон": ground_truth(document, page),
            "время_сек": latency,
        })

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULTS_DIR, f"docile_run_{stamp}.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["запрос", "результат", "эталон", "время_сек"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nГотово: {len(rows)} документов -> {out_path}")


if __name__ == "__main__":
    run()
