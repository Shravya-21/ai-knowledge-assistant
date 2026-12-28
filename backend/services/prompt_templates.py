def build_rag_prompt(context_chunks: list[dict], question: str) -> str:
    """
    Build a delimited RAG prompt using f-strings, conditional rules,
    and a chain-of-thought instruction.
    """
    # Combine the retrieved chunks into one readable context block
    formatted_context = "\n\n".join(
        f"[Chunk {chunk['chunk_index']}]\n{chunk['content']}"
        for chunk in context_chunks
    )

    prompt = f"""You are a helpful AI Knowledge Assistant for Acme Tech.
Answer the user's question using ONLY the context delimited by triple backticks below.

Rules:
- If the answer is present in the context, explain your reasoning step by step based on the relevant chunk, then give a clear final answer.
- Always cite the chunk number (e.g., [Chunk 1]) where you found the information.
- If the answer is NOT present in the context, respond with: "I don't have enough information in the provided document to answer that."
- Do not make up facts or use outside knowledge.

Context:
```{formatted_context}```

Question: {question}
"""
    return prompt