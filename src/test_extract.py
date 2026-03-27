from extract import load_documents_from_folder

docs = load_documents_from_folder("data/brochures")
print(f"Loaded {len(docs)} documents.")
for doc in docs[:2]:
    print("=" * 80)
    print("SOURCE:", doc["source"])
    print(doc["text"][:1000])
