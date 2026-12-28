import re

STOP_WORDS = {
    "the", "is", "at", "which", "on", "a", "an", "and", "or", "in",
    "to", "for", "of", "with", "do", "does", "are", "how", "what", "many",
    "can", "i", "from", "by", "as", "it", "this", "that",
}


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in STOP_WORDS}


def retrieve_top_chunks(query: str, chunks: list[dict], top_k: int = 2) -> list[dict]:
    """Return the top_k chunks that share the most meaningful words with the query."""
    query_tokens = _tokenize(query)
    if not query_tokens or not chunks:
        return []

    scored = []
    for chunk in chunks:
        chunk_tokens = _tokenize(chunk["content"])
        score = len(query_tokens & chunk_tokens)
        if score > 0:
            scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]