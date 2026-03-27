def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    text = " ".join(text.split())  # clean excessive whitespace
    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end]
        chunks.append(chunk)

        if end == text_length:
            break

        start = end - overlap

    return chunks


def chunk_documents(documents: list[dict], chunk_size: int = 700, overlap: int = 120) -> list[dict]:
    chunked_docs = []

    for doc in documents:
        chunks = chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap)
        for i, chunk in enumerate(chunks):
            chunked_docs.append({
                "chunk_id": f'{doc["source"]}_chunk_{i}',
                "source": doc["source"],
                "chunk_index": i,
                "text": chunk
            })

    return chunked_docs
