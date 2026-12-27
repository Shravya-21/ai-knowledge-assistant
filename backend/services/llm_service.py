import os
from abc import ABC, abstractmethod
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()

# 1. The Interface (just like a TypeScript interface)
class LLMProvider(ABC):
    @abstractmethod
    def generate_text(self, messages: List[Dict[str, str]], system_prompt: str = "") -> Dict:
        """Send chat messages and return a standardized response dict."""
        pass

# 2. Our Active Default: Mock Provider ($0 cost)
class MockLLMProvider(LLMProvider):
    def generate_text(self, messages: List[Dict[str, str]], system_prompt: str = "") -> Dict:
        last_user_message = messages[-1]["content"] if messages else ""
        return {
            "provider": "mock",
            "model": "mock-gpt-local",
            "reply": f"[Mock AI Response] I received your question: '{last_user_message}'. "
                     f"Once real LLM integration is approved, I will answer this using your documents.",
            "usage": {
                "prompt_tokens": len(last_user_message.split()) + len(system_prompt.split()),
                "completion_tokens": 20,
                "total_tokens": len(last_user_message.split()) + len(system_prompt.split()) + 20,
            },
        }


# 3. The Factory (reads .env and returns the active provider)
def get_llm_provider() -> LLMProvider:
    provider_name = os.getenv("LLM_PROVIDER", "mock").lower()
    if provider_name == "mock":
        return MockLLMProvider()
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider_name}")