import os
from typing import List, Dict
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from services.llm_service import get_llm_provider
from services.document_service import extract_text_from_pdf, chunk_text
from services.retrieval_service import retrieve_top_chunks
from services.prompt_templates import build_rag_messages

from services.db_service import (
    init_db,
    save_document_with_chunks,
    get_all_chunks,
    search_similar_chunks,
)
from services.embedding_service import embed_text, embed_texts

app = FastAPI(title="AI Knowledge Assistant API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str
    top_k: int = 2
    mode: str = "vector"  # "vector" or "keyword"


class ChatRequest(BaseModel):
    messages: List[Dict[str, str]]
    system_prompt: str = "You are a helpful AI Knowledge Assistant."


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/api/info")
def get_info():
    return {
        "app_name": "AI Knowledge Assistant",
        "active_provider": os.getenv("LLM_PROVIDER", "mock"),
        "status": "ready",
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    llm = get_llm_provider()
    return llm.generate_text(
        messages=request.messages,
        system_prompt=request.system_prompt,
    )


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
        embeddings = embed_texts([c["content"] for c in chunks])
        for chunk, embedding in zip(chunks, embeddings):
            chunk["embedding"] = embedding

        document_id = save_document_with_chunks(
            file.filename,
            result["page_count"],
            result["char_count"],
            chunks,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {str(e)}")

    return {
        "document_id": document_id,
        "filename": file.filename,
        "page_count": result["page_count"],
        "char_count": result["char_count"],
        "total_chunks": len(chunks),
        "sample_chunks": chunks[:2],
    }


@app.post("/api/ask")
def ask_question(request: AskRequest):
    if request.mode == "keyword":
        chunks = get_all_chunks()
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No chunks found in the database. Upload a PDF via /api/documents/upload first.",
            )
        matched_chunks = retrieve_top_chunks(request.question, chunks, top_k=request.top_k)
    else:
        try:
            query_embedding = embed_text(request.question)
            matched_chunks = search_similar_chunks(
                query_embedding,
                top_k=request.top_k,
                min_similarity=0.3,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Vector retrieval failed: {str(e)}")

    if not matched_chunks:
        return {
            "question": request.question,
            "answer": "I don't have enough information in the provided document to answer that.",
            "provider": None,
            "model": None,
            "usage": None,
            "matched_chunks": [],
        }

    system_prompt, user_prompt = build_rag_messages(matched_chunks, request.question)

    try:
        llm = get_llm_provider()
        llm_result = llm.generate_text(
            messages=[{"role": "user", "content": user_prompt}],
            system_prompt=system_prompt,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM generation failed: {str(e)}")

    return {
        "question": request.question,
        "answer": llm_result["reply"],
        "provider": llm_result["provider"],
        "model": llm_result["model"],
        "usage": llm_result["usage"],
        "matched_chunks": matched_chunks,
    }

@app.get("/api/documents")
def get_documents():
    return {"documents": list_documents()}


@app.delete("/api/documents/{document_id}")
def remove_document(document_id: int):
    deleted = delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True, "document_id": document_id}