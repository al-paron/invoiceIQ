import csv
import json
import os

from corpus import load_corpus
from retriever import Retriever

K_VALUES = [1, 3, 5]
N_INDEX = int(os.getenv("N_INDEX", 1000))
N_QUERIES = int(os.getenv("N_QUERIES", 200))


def evaluate():
    corpus = load_corpus("train", N_INDEX)
    retriever = Retriever(corpus)
    queries = load_corpus("val", N_QUERIES)

    hits = {k: 0 for k in K_VALUES}
    reciprocal_ranks = []
    details = []

    for query in queries:
        ranked = retriever.retrieve(query["text"], k=max(K_VALUES))
        match_ranks = [i + 1 for i, (item, _) in enumerate(ranked) if item["cluster_id"] == query["cluster_id"]]
        rr = 1 / match_ranks[0] if match_ranks else 0.0
        reciprocal_ranks.append(rr)
        for k in K_VALUES:
            hits[k] += any(r <= k for r in match_ranks)
        details.append({
            "query_docid": query["docid"],
            "query_cluster": query["cluster_id"],
            "top1_docid": ranked[0][0]["docid"] if ranked else None,
            "top1_cluster": ranked[0][0]["cluster_id"] if ranked else None,
            "reciprocal_rank": round(rr, 3),
        })

    n = len(queries)
    summary = {f"recall@{k}": round(hits[k] / n, 3) for k in K_VALUES}
    summary["mrr"] = round(sum(reciprocal_ranks) / n, 3)
    summary["n_queries"] = n
    summary["n_index"] = N_INDEX

    os.makedirs("results", exist_ok=True)
    with open("results/retriever_eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open("results/retriever_eval_details.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0].keys()))
        writer.writeheader()
        writer.writerows(details)

    print(summary)


if __name__ == "__main__":
    evaluate()
