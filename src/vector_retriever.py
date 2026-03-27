import chromadb
from chromadb.config import Settings
from embed_store import get_embeddings_batch


class ChromaVectorStore:
    def __init__(self, db_path: str = "chroma_db", collection_name: str = "rag_chunks"):
        self.client = chromadb.PersistentClient(path=db_path, settings=Settings())
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_chunks(self, chunked_docs: list[dict], batch_size: int = 20):
        """
        Add chunked documents to ChromaDB with explicit embeddings.
        """
        for i in range(0, len(chunked_docs), batch_size):
            batch = chunked_docs[i:i + batch_size]

            ids = [doc["chunk_id"] for doc in batch]
            texts = [doc["text"] for doc in batch]
            metadatas = [
                {
                    "source": doc["source"],
                    "chunk_index": doc["chunk_index"]
                }
                for doc in batch
            ]

            embeddings = get_embeddings_batch(texts)

            self.collection.add(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
                embeddings=embeddings
            )

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Run vector similarity search using the query embedding.
        """
        query_embedding = get_embeddings_batch([query])[0]

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        formatted_results = []
        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for doc_id, doc_text, metadata, distance in zip(ids, documents, metadatas, distances):
            formatted_results.append({
                "chunk_id": doc_id,
                "text": doc_text,
                "source": metadata.get("source", ""),
                "chunk_index": metadata.get("chunk_index", -1),
                "vector_distance": float(distance)
            })

        return formatted_results
