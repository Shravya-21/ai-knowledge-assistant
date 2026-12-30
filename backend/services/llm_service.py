import os
from abc import ABC, abstractmethod
from typing import List, Dict
from dotenv import load_dotenv
from openai import OpenAI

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

# 3. Groq Provider (OpenAI-compatible free tier)
class GroqLLMProvider(LLMProvider):
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is missing in backend/.env")

        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        self.client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key,
        )

    def generate_text(self, messages: List[Dict[str, str]], system_prompt: str = "") -> Dict:
        full_messages = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=full_messages,
            temperature=0.1,
        )

        usage = response.usage
        return {
            "provider": "groq",
            "model": self.model,
            "reply": response.choices[0].message.content,
            "usage": {
                "prompt_tokens": usage.prompt_tokens if usage else 0,
                "completion_tokens": usage.completion_tokens if usage else 0,
                "total_tokens": usage.total_tokens if usage else 0,
            },
        }


# 4. The Factory (reads .env and returns the active provider)
def get_llm_provider() -> LLMProvider:
    provider_name = os.getenv("LLM_PROVIDER", "mock").lower()
    if provider_name == "mock":
        return MockLLMProvider()
    if provider_name == "groq":
        return GroqLLMProvider()
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider_name}")