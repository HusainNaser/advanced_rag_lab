from rank_bm25 import BM25Okapi

class BM25Retriever:
    def __init__(self, chunked_docs: list[dict]):
        self.chunked_docs = chunked_docs
        self.tokenized_corpus = [doc["text"].lower().split() for doc in chunked_docs]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        scored_docs = []
        for doc, score in zip(self.chunked_docs, scores):
            scored_docs.append({
                **doc,
                "bm25_score": float(score)
            })

        scored_docs.sort(key=lambda x: x["bm25_score"], reverse=True)
        return scored_docs[:top_k]
