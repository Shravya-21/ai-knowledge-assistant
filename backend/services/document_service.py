from io import BytesIO
from pypdf import PdfReader


def extract_text_from_pdf(file_bytes: bytes) -> dict:
    """Read raw PDF bytes and return extracted text and metadata."""
    reader = PdfReader(BytesIO(file_bytes))
    pages_text = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages_text.append(f"--- Page {page_num} ---\n{text.strip()}")

    full_text = "\n\n".join(pages_text)

    return {
        "page_count": len(reader.pages),
        "char_count": len(full_text),
        "text": full_text,
    }

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[dict]:
    """Split text into overlapping chunks for RAG retrieval."""
    if not text or not text.strip():
        return []

    chunks = []
    start = 0
    chunk_index = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append({
                "chunk_index": chunk_index,
                "char_count": len(chunk),
                "content": chunk,
            })
            chunk_index += 1

        start += chunk_size - overlap

    return chunks