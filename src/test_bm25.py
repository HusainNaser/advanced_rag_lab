from extract import load_documents_from_folder
from chunking import chunk_documents
from lexical_retriever import BM25Retriever

docs = load_documents_from_folder("data/brochures")
chunks = chunk_documents(docs)

retriever = BM25Retriever(chunks)

query = "What activities are covered for scuba diving?"
results = retriever.search(query, top_k=3)

for i, result in enumerate(results, start=1):
    print("=" * 80)
    print(f"Result {i}")
    print("Source:", result["source"])
    print("Score:", result["bm25_score"])
    print(result["text"])
