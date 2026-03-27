from config import openai_client, AZURE_OPENAI_CHAT_MODEL


def build_context(chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(
            f"[Source {i}: {chunk['source']} | Chunk {chunk['chunk_index']}]\n{chunk['text']}"
        )
    return "\n\n".join(parts)


def generate_grounded_answer(query: str, context_chunks: list[dict]) -> str:
    context = build_context(context_chunks)

    system_prompt = (
        "You are a helpful AI assistant. "
        "Answer the user using ONLY the context provided. "
        "If the answer is not in the context, say clearly that the information is not available in the provided documents."
    )

    user_prompt = f"""
Context:
{context}

Question:
{query}

Answer clearly and concisely. Include references to the sources when relevant.
"""

    response = openai_client.chat.completions.create(
        model=AZURE_OPENAI_CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content
