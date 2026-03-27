from extract import load_documents_from_folder
from chunking import chunk_documents
from lexical_retriever import BM25Retriever
from vector_retriever import ChromaVectorStore
from hybrid_retriever import HybridRetriever
from reranker import CrossEncoderReranker
from generator import generate_grounded_answer


def main():
    print("Loading documents...")
    docs = load_documents_from_folder("data/brochures")

    print("Chunking documents...")
    chunks = chunk_documents(docs)

    print("Preparing retrievers...")
    bm25 = BM25Retriever(chunks)
    vector_store = ChromaVectorStore()
    hybrid = HybridRetriever(bm25, vector_store)
    reranker = CrossEncoderReranker()

    query = input("\nEnter your question: ").strip()

    print("\nRunning hybrid retrieval...")
    candidates = hybrid.search(query, final_top_k=8)

    print("Running reranking...")
    top_chunks = reranker.rerank(query, candidates, top_k=5)

    print("Generating final answer...")
    answer = generate_grounded_answer(query, top_chunks)

    print("\n" + "=" * 80)
    print("FINAL ANSWER")
    print("=" * 80)
    print(answer)

    print("\n" + "=" * 80)
    print("TOP SOURCES USED")
    print("=" * 80)
    for i, chunk in enumerate(top_chunks, start=1):
        print(f"{i}. {chunk['source']} | Chunk {chunk['chunk_index']} | Score: {chunk['rerank_score']:.4f}")


if __name__ == "__main__":
    main()
