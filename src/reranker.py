from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        documents = [c["text"] for c in candidates]

        ranked = self.model.rank(
            query=query,
            documents=documents,
            top_k=min(top_k, len(documents))
        )

        reranked_results = []
        for item in ranked:
            original = candidates[item["corpus_id"]]
            reranked_results.append({
                **original,
                "rerank_score": float(item["score"])
            })

        return reranked_results
