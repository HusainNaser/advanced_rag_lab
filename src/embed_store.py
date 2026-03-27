from typing import List
from config import openai_client, AZURE_OPENAI_EMBEDDING_MODEL


def get_embedding(text: str) -> List[float]:
    """
    Convert one piece of text into an embedding vector using Azure OpenAI.
    """
    response = openai_client.embeddings.create(
        model=AZURE_OPENAI_EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding


def get_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """
    Convert multiple texts into embeddings.
    """
    response = openai_client.embeddings.create(
        model=AZURE_OPENAI_EMBEDDING_MODEL,
        input=texts
    )
    return [item.embedding for item in response.data]
