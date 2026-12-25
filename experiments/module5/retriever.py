from bm25 import BM25, tokenize


class Retriever:
    def __init__(self, corpus):
        self.corpus = corpus
        self.bm25 = BM25().fit([tokenize(item["text"]) for item in corpus])

    def retrieve(self, query_text, k=1):
        scores = self.bm25.scores(tokenize(query_text))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(self.corpus[i], scores[i]) for i in ranked[:k]]
