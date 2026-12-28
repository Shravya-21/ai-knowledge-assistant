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