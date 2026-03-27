from extract import load_documents_from_folder
from chunking import chunk_documents
from lexical_retriever import BM25Retriever
from vector_retriever import ChromaVectorStore
from hybrid_retriever import HybridRetriever
from reranker import CrossEncoderReranker

docs = load_documents_from_folder("data/brochures")
chunks = chunk_documents(docs)

bm25 = BM25Retriever(chunks)
vector_store = ChromaVectorStore()
hybrid = HybridRetriever(bm25, vector_store)
reranker = CrossEncoderReranker()

query = "Do the company perks include underwater activities like scuba diving?"
candidates = hybrid.search(query, final_top_k=8)
reranked = reranker.rerank(query, candidates, top_k=5)

for i, result in enumerate(reranked, start=1):
    print("=" * 80)
    print(f"Reranked Result {i}")
    print("Source:", result["source"])
    print("Rerank Score:", result["rerank_score"])
    print(result["text"])
