from extract import load_documents_from_folder
from chunking import chunk_documents
from lexical_retriever import BM25Retriever
from vector_retriever import ChromaVectorStore
from hybrid_retriever import HybridRetriever

docs = load_documents_from_folder("data/brochures")
chunks = chunk_documents(docs)

bm25 = BM25Retriever(chunks)
vector_store = ChromaVectorStore()
hybrid = HybridRetriever(bm25, vector_store)

query = "Do the company perks include underwater activities like scuba diving?"
results = hybrid.search(query)

for i, result in enumerate(results, start=1):
    print("=" * 80)
    print(f"Hybrid Result {i}")
    print("Source:", result["source"])
    print("Hybrid Score:", result["hybrid_score"])
    print("BM25 Score:", result["bm25_score"])
    print("Vector Score:", result["vector_score"])
    print(result["text"])
