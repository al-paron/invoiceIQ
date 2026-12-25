import math
import re
from collections import Counter


def tokenize(text):
    return re.findall(r"[a-zA-Zа-яА-Я0-9]+", text.lower())


class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, tokenized_docs):
        self.docs = tokenized_docs
        self.doc_lens = [len(d) for d in tokenized_docs]
        self.avgdl = sum(self.doc_lens) / len(tokenized_docs)
        self.doc_freqs = [Counter(d) for d in tokenized_docs]
        df = Counter()
        for d in tokenized_docs:
            for term in set(d):
                df[term] += 1
        n = len(tokenized_docs)
        self.idf = {term: math.log((n - f + 0.5) / (f + 0.5) + 1) for term, f in df.items()}
        return self

    def scores(self, query_tokens):
        result = []
        for freqs, dl in zip(self.doc_freqs, self.doc_lens):
            score = 0.0
            for term in query_tokens:
                f = freqs.get(term, 0)
                if f == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                score += idf * f * (self.k1 + 1) / denom
            result.append(score)
        return result
