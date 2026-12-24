import csv
import json
import re
import statistics

from data import load_samples, score
from llm import call_llm
from prompts import USER_TEXT, VERSIONS

N_DOCS = 10
TEMPERATURE = 0.0


def parse_json(text: str):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def run():
    samples = load_samples(N_DOCS)
    summary, details = [], {}

    for name, prompt in VERSIONS:
        print(f"== {name}")
        correct = total = valid_json = 0
        latencies, costs, tokens_out = [], [], []
        details[name] = []

        for docid, image, truth in samples:
            try:
                result = call_llm(prompt, USER_TEXT, image, TEMPERATURE)
            except Exception as error:
                details[name].append({"docid": docid, "error": str(error)})
                continue

            parsed = parse_json(result["text"])
            valid_json += parsed is not None
            sc = score(parsed or {}, truth)
            correct += sc["correct"]
            total += sc["total"]
            latencies.append(result["latency"])
            costs.append(result["cost"])
            tokens_out.append(result["tokens_out"])
            details[name].append({"docid": docid, "parsed": parsed, "truth": truth, **sc,
                                  "latency": result["latency"], "tokens_out": result["tokens_out"]})

        n = len(samples)
        summary.append({
            "версия": name,
            "точность_полей": round(correct / total, 3) if total else 0,
            "валидный_JSON": round(valid_json / n, 2),
            "время_сек_медиана": round(statistics.median(latencies), 2) if latencies else None,
            "токены_ответа_среднее": round(statistics.mean(tokens_out)) if tokens_out else None,
            "цена_usd_за_страницу": round(statistics.mean(costs), 6) if costs else None,
        })
        print(summary[-1])

    with open("results/exp1_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with open("results/exp1_details.json", "w", encoding="utf-8") as f:
        json.dump(details, f, ensure_ascii=False, indent=1)
    print("Готово: results/exp1_summary.csv")


if __name__ == "__main__":
    run()
