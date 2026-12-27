from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict
from services.llm_service import get_llm_provider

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