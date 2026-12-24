import json

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from llm_usage import extract

app = FastAPI(title="InvoiceIQ")


@app.post("/extract")
def extract_invoice(file: UploadFile = File(...), temperature: float = Form(0.0, ge=0, le=2)):
    if file.content_type not in ("image/png", "image/jpeg"):
        raise HTTPException(status_code=400, detail="Нужна картинка PNG или JPG")

    try:
        return extract(file.file.read(), file.content_type, temperature)
    except json.JSONDecodeError:
        raise HTTPException(status_code=502, detail="Модель вернула невалидный JSON")
