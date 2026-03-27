from vector_retriever import ChromaVectorStore

store = ChromaVectorStore()

query = "What activities include scuba diving or underwater lessons?"
results = store.search(query, top_k=3)

for i, result in enumerate(results, start=1):
    print("=" * 80)
    print(f"Result {i}")
    print("Source:", result["source"])
    print("Chunk Index:", result["chunk_index"])
    print("Distance:", result["vector_distance"])
    print(result["text"])
