from extract import load_documents_from_folder
from chunking import chunk_documents

docs = load_documents_from_folder("data/brochures")
chunks = chunk_documents(docs)

print(f"Original docs: {len(docs)}")
print(f"Total chunks: {len(chunks)}")
print("=" * 80)
print(chunks[0]["chunk_id"])
print(chunks[0]["text"])
