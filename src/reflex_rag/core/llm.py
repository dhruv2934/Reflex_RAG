from langchain_nvidia_ai_endpoints import ChatNVIDIA
from ..config import Settings


def create_llm(settings: Settings):
    return ChatNVIDIA(base_url=settings.base_url, model=settings.chat_model,
                      api_key=settings.api_key, temperature=settings.temperature,
                      max_completion_tokens=settings.max_completion_tokens)
