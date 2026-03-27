from extract import load_documents_from_folder
from chunking import chunk_documents
from embed_store import get_embedding

docs = load_documents_from_folder("data/brochures")
chunks = chunk_documents(docs)

sample_text = chunks[0]["text"]
embedding = get_embedding(sample_text)

print("Chunk text:")
print(sample_text[:300])
print("\nEmbedding length:")
print(len(embedding))
print("\nFirst 10 numbers:")
print(embedding[:10])
