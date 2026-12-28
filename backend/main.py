from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict
from services.llm_service import get_llm_provider
from fastapi import FastAPI, UploadFile, File, HTTPException
from services.document_service import extract_text_from_pdf, chunk_text

app = FastAPI(title="AI Knowledge Assistant API")


class ChatRequest(BaseModel):
    messages: List[Dict[str, str]]
    system_prompt: str = "You are a helpful AI Knowledge Assistant."


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/api/chat")
def chat(request: ChatRequest):
    llm = get_llm_provider()
    return llm.generate_text(
        messages=request.messages,
        system_prompt=request.system_prompt,
    )

@app.get("/api/info")
def get_info():
    return {"app_name": "AI Knowledge Assistant", "active_provider": os.getenv("LLM_PROVIDER", "mock"), "status": "ready"}


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = extract_text_from_pdf(file_bytes)
        chunks = chunk_text(result["text"], chunk_size=500, overlap=100)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read PDF: {str(e)}")

    return {
        "filename": file.filename,
        "page_count": result["page_count"],
        "char_count": result["char_count"],
        "total_chunks": len(chunks),
        "sample_chunks": chunks[:2],
    }