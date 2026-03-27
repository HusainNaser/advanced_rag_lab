from collections import defaultdict


class HybridRetriever:
    def __init__(self, bm25_retriever, vector_store):
        self.bm25_retriever = bm25_retriever
        self.vector_store = vector_store

    def search(self, query: str, top_k_bm25: int = 10, top_k_vector: int = 10, final_top_k: int = 8) -> list[dict]:
        bm25_results = self.bm25_retriever.search(query, top_k=top_k_bm25)
        vector_results = self.vector_store.search(query, top_k=top_k_vector)

        merged = defaultdict(lambda: {
            "chunk_id": "",
            "text": "",
            "source": "",
            "chunk_index": -1,
            "bm25_score": 0.0,
            "vector_score": 0.0
        })

        # Normalize BM25 by rank
        for rank, result in enumerate(bm25_results, start=1):
            key = result["chunk_id"]
            merged[key]["chunk_id"] = result["chunk_id"]
            merged[key]["text"] = result["text"]
            merged[key]["source"] = result["source"]
            merged[key]["chunk_index"] = result["chunk_index"]
            merged[key]["bm25_score"] = 1.0 / rank

        # Normalize vector search by rank
        for rank, result in enumerate(vector_results, start=1):
            key = result["chunk_id"]
            merged[key]["chunk_id"] = result["chunk_id"]
            merged[key]["text"] = result["text"]
            merged[key]["source"] = result["source"]
            merged[key]["chunk_index"] = result["chunk_index"]
            merged[key]["vector_score"] = 1.0 / rank

        combined = []
        for item in merged.values():
            item["hybrid_score"] = item["bm25_score"] + item["vector_score"]
            combined.append(item)

        combined.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return combined[:final_top_k]
