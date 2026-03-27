from extract import load_documents_from_folder
from chunking import chunk_documents
from vector_retriever import ChromaVectorStore

docs = load_documents_from_folder("data/brochures")
chunks = chunk_documents(docs)

store = ChromaVectorStore()
store.add_chunks(chunks)

print(f"Stored {len(chunks)} chunks in ChromaDB.")
